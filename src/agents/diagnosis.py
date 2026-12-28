"""Agent Diagnosta (DiagnosisAgent).

Realizuje scenariusze:
- WF-2: dopasowanie zadania w bazie wiedzy ('same' / 'variant' / 'none'),
  pobranie wzorca rozwiązania (`reference_solution`) i zdiagnozowanie miejsca
  oraz typu błędu w próbie studenta (z rozróżnieniem 'new_issue' i 'same_issue').
- WF-3: wykrycie niejasnej lub niepełnej próby studenta i wstrzymanie
  wykonania grafu przez LangGraph `interrupt()` w celu doprecyzowania.
- WF-4: odczyt `reference_solution` przez DiagnosisAgent i przekazanie dalej
  wyłącznie diagnozy bez ujawniania surowego wzorca ani wyniku końcowego.
- WF-10: bezpieczna obsługa błędów API/LLM z zapisem `error` oraz `Performative.FAILURE`.
"""

from typing import Any

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt
from pydantic import BaseModel

from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import (
    get_reference_solution,
    match_task_in_bank,
    retrieve_knowledge,
)
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import DiagnosisResult
from src.schemas.state import GraphState

DEFAULT_DIAGNOSIS_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"


_DIAGNOSIS_SYSTEM_PROMPT = """Jesteś Agentem Diagnostą (DiagnosisAgent) w systemie wspomagania nauki.
Twoim zadaniem jest porównanie próby studenta z treścią zadania, zatwierdzonym wzorcem
rozwiązania (`reference_solution`), materiałami wykładowymi oraz ewentualną poprzednią diagnozą.

Zasady wypełniania pól `DiagnosisResult`:
1. `task_match` oraz `matched_task_id`:
   - `'same'`: zadanie studenta ma tę samą treść i dane co kandydat z banku (wpisz `matched_task_id` kandydata).
   - `'variant'`: zadanie realizuje ten sam schemat matematyczny, ale ma inne liczby lub dodatkowe podpunkty
     (wpisz `matched_task_id` kandydata).
   - `'none'`: brak odpowiednika w banku lub kandydat z banku dotyczy innego problemu (ustaw `matched_task_id=null`).
2. `needs_clarification` i `clarification_question`:
   - Ustaw `needs_clarification=True`, `attempt_status='unclear'` i podaj krótkie pytanie po polsku
     w `clarification_question`, jeśli student nie podał swojej próby, podał tylko ogólnik
     ("nie wiem", "pomóż") albo zapis jest urwany/nieczytelny.
   - Gdy można ocenić rozwiązanie, ustaw `needs_clarification=False` i `clarification_question=null`.
3. `attempt_status`, `error_location`, `error_description`:
   - `'solved'`: rozwiązanie i wynik końcowy są w pełni poprawne (`error_location=null`, `error_description=null`).
   - `'same_issue'`: student powtarza ten sam błąd, który wskazano w poprzedniej diagnozie.
   - `'new_issue'`: pierwszy błąd w próbie (lub nowy błąd po poprawieniu poprzedniego).
     Wskaż PIERWSZY krok z błędem w `error_location` i opisz go w `error_description`.
   - Jeśli zadanie nie ma wzorca w banku (`task_match='none'`) lub jest wariantem (`'variant'`),
     rozwiąż je wewnętrznie krok po kroku i na tej podstawie oceń próbę studenta.
4. Ochrona wzorca:
   - NIGDY nie podawaj w `error_description` gotowego wyniku końcowego, poprawnych liczb z klucza
     ani surowego wzorca rozwiązania — raport trafia do TutorAgent."""


def _build_default_llm(model_name: str = DEFAULT_DIAGNOSIS_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Diagnosty."""
    return ChatGroq(model=model_name, temperature=0)


def _quick_clarity_question(task_text: str, student_attempt: str) -> str | None:
    """Szybka heurystyka wyłapująca puste lub trywialne próby przed wywołaniem LLM (WF-3)."""
    combined = f"{task_text} {student_attempt}".strip()
    if len(combined) < 15:
        return "Podaj proszę pełną treść zadania oraz swój dotychczasowy sposób rozwiązania."

    attempt_clean = student_attempt.strip()
    if len(attempt_clean) < 8:
        return "Widzę treść zadania, ale brakuje Twojej próby rozwiązania. Napisz proszę, od jakiego wzoru lub kroku zaczynasz i jaki wynik otrzymałeś."

    trivial_phrases = {
        "nie wiem",
        "nie rozumiem",
        "pomocy",
        "pomoz",
        "pomóż",
        "jak to zrobic",
        "jak to zrobić",
    }
    if attempt_clean.lower().rstrip(".!?") in trivial_phrases:
        return "Napisz proszę, który element zadania sprawia największą trudność lub pokaż chociaż pierwszy krok obliczeń, żebym mógł dokładnie wskazać błąd."
    return None


def _format_previous_diagnosis(prev: DiagnosisResult | dict[str, Any] | None) -> str:
    """Formatuje poprzednią diagnozę ze stanu grafu na potrzeby wykrycia 'same_issue'."""
    if prev is None:
        return "(brak — to pierwsza próba w sesji)"
    if isinstance(prev, BaseModel):
        data = prev.model_dump()
    else:
        data = dict(prev)
    return f"status={data.get('attempt_status')}, miejsce={data.get('error_location')}, opis={data.get('error_description')}"


def _ask_student_clarification(
    state: GraphState,
    question: str,
    current_attempt: str,
    new_acl: list[ACLMessage],
) -> tuple[str, str]:
    """Rejestruje QUERY_REF, wstrzymuje graf (`interrupt`) i dopisuje odpowiedź studenta."""
    new_acl.append(
        acl(
            state,
            Performative.QUERY_REF,
            AgentName.DIAGNOSIS,
            AgentName.STUDENT,
            action="request_clarification",
            protocol=Protocol.QUERY,
            question=question,
        )
    )
    user_reply = interrupt(
        {
            "agent": AgentName.DIAGNOSIS.value,
            "workflow": "WF-3",
            "question": question,
        }
    )
    clarified_text = str(user_reply).strip()
    enriched_attempt = (f"{current_attempt}\n\nDoprecyzowanie studenta:\n{clarified_text}").strip()

    new_acl.append(
        acl(
            state,
            Performative.INFORM,
            AgentName.STUDENT,
            AgentName.DIAGNOSIS,
            action="provide_clarification",
            protocol=Protocol.QUERY,
            clarification=clarified_text,
        )
    )
    return enriched_attempt, clarified_text


def diagnosis_node(
    state: GraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Węzeł LangGraph dla Agenta Diagnosty (WF-2, WF-3, WF-4, WF-10)."""
    configurable = (config or {}).get("configurable", {})
    candidate_threshold: float = float(configurable.get("candidate_threshold", 0.75))

    task_text = (state.get("task") or "").strip()
    student_attempt = (state.get("attempt") or state.get("recognized_text") or "").strip()
    prev_diagnosis = state.get("diagnosis")

    new_acl: list[ACLMessage] = [
        acl(
            state,
            Performative.REQUEST,
            AgentName.COORDINATOR,
            AgentName.DIAGNOSIS,
            action="diagnose_attempt",
            protocol=Protocol.REQUEST,
            task=task_text,
            attempt=student_attempt,
        )
    ]

    try:
        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        target_collection: Collection = configurable.get("collection") or get_chroma_collection()

        # --- WF-3 (szybka ścieżka): oczywisty brak próby przed wywołaniem LLM ---
        applied_clarification: str | None = (state.get("clarification") or "").strip() or None
        clarified_once = False

        quick_question = _quick_clarity_question(task_text, student_attempt)
        if quick_question is not None:
            student_attempt, applied_clarification = _ask_student_clarification(
                state=state,
                question=quick_question,
                current_attempt=student_attempt,
                new_acl=new_acl,
            )
            clarified_once = True

        # --- WF-2: Dopasowanie zadania w banku wiedzy i pobranie kontekstu ---
        search_query = task_text or student_attempt
        new_acl.append(
            acl(
                state,
                Performative.QUERY_REF,
                AgentName.DIAGNOSIS,
                AgentName.KNOWLEDGE_BASE,
                action="match_task_and_fetch_reference",
                protocol=Protocol.QUERY,
                query=search_query[:300],
            )
        )

        matched_tasks = match_task_in_bank(
            task_query=search_query,
            requester=AgentName.DIAGNOSIS,
            top_k=3,
            collection=target_collection,
        )
        top_candidate = matched_tasks[0] if matched_tasks and matched_tasks[0].similarity >= candidate_threshold else None
        candidate_task_id = top_candidate.task_id if top_candidate else None

        ref_chunks = (
            get_reference_solution(
                task_id=candidate_task_id,
                requester=AgentName.DIAGNOSIS,
                collection=target_collection,
            )
            if candidate_task_id
            else []
        )
        reference_text = "\n\n".join(c.text for c in ref_chunks if c.text)

        theory_hits = retrieve_knowledge(
            query=search_query,
            requester=AgentName.DIAGNOSIS,
            top_k=3,
            doc_types=["material"],
            collection=target_collection,
        )
        theory_context = "\n".join(f"- [{h.source_file}, {h.slide_or_page}]: {h.text}" for h in theory_hits)

        new_acl.append(
            acl(
                state,
                Performative.INFORM,
                AgentName.KNOWLEDGE_BASE,
                AgentName.DIAGNOSIS,
                action="knowledge_base_context",
                protocol=Protocol.QUERY,
                candidate_task_id=candidate_task_id,
                candidate_similarity=top_candidate.similarity if top_candidate else None,
                has_reference_solution=bool(reference_text),
                theory_chunks_count=len(theory_hits),
            )
        )

        # --- WF-2 + WF-3 + WF-4: Ustrukturyzowana diagnoza przez LLM ---
        diagnoser = llm.with_structured_output(DiagnosisResult)

        def _run_llm_diagnosis(attempt_text: str, allow_clarification: bool) -> DiagnosisResult:
            candidate_block = (
                f"ID: {top_candidate.task_id} | źródło: {top_candidate.source_file} "
                f"({top_candidate.slide_or_page}) | podobieństwo wektorowe: {top_candidate.similarity:.3f}\n"
                f"Treść z banku:\n{top_candidate.text}"
                if top_candidate
                else "(brak kandydata w banku zadań powyżej progu podobieństwa — ustaw task_match='none')"
            )
            clarify_note = (
                "" if allow_clarification else "\nUWAGA: Student udzielił już doprecyzowania powyżej — nie żądaj kolejnego (`needs_clarification=False`)."
            )
            human_prompt = (
                f"Poprzednia diagnoza w tej sesji:\n{_format_previous_diagnosis(prev_diagnosis)}\n\n"
                f"Treść zadania od studenta:\n{task_text or '(zawarta w próbie)'}\n\n"
                f"Najlepszy kandydat z banku zadań:\n{candidate_block}\n\n"
                f"Zatwierdzone rozwiązanie wzorcowe kandydata (TYLKO do wewnętrznej weryfikacji WF-4):\n"
                f"{reference_text or '(brak wzorca w bazie — zweryfikuj samodzielnie)'}\n\n"
                f"Powiązane fragmenty wykładu:\n{theory_context or '(brak)'}\n\n"
                f"Próba rozwiązania studenta:\n{attempt_text}"
                f"{clarify_note}"
            )
            return diagnoser.invoke(
                [
                    SystemMessage(content=_DIAGNOSIS_SYSTEM_PROMPT),
                    HumanMessage(content=human_prompt),
                ]
            )

        diagnosis = _run_llm_diagnosis(
            attempt_text=student_attempt,
            allow_clarification=not clarified_once,
        )

        # Jeśli LLM uznał próbę za nieczytelną/niepełną (WF-3), wstrzymujemy graf i ponawiamy po odpowiedzi
        if diagnosis.needs_clarification and not clarified_once:
            question = diagnosis.clarification_question or "Doprecyzuj proszę swoje obliczenia lub zapis krok po kroku."
            student_attempt, applied_clarification = _ask_student_clarification(
                state=state,
                question=question,
                current_attempt=student_attempt,
                new_acl=new_acl,
            )
            diagnosis = _run_llm_diagnosis(
                attempt_text=student_attempt,
                allow_clarification=False,
            )

        # Wymuszenie spójności `task_match` / `matched_task_id` z wynikiem wyszukiwania w bazie
        if top_candidate is None or not candidate_task_id:
            diagnosis = diagnosis.model_copy(update={"task_match": "none", "matched_task_id": None})
        elif diagnosis.task_match in ("same", "variant"):
            diagnosis = diagnosis.model_copy(update={"matched_task_id": candidate_task_id})

        new_acl.append(
            acl(
                state,
                Performative.INFORM,
                AgentName.DIAGNOSIS,
                AgentName.COORDINATOR,
                action="diagnosis_completed",
                protocol=Protocol.REQUEST,
                attempt_status=diagnosis.attempt_status,
                diagnosis=diagnosis.model_dump(mode="json"),
            )
        )

        result: dict[str, Any] = {
            "attempt_status": diagnosis.attempt_status,
            "diagnosis": diagnosis,
            "has_reference": bool(reference_text) and diagnosis.task_match != "none",
            "acl_log": new_acl,
        }
        if applied_clarification is not None:
            result["attempt"] = student_attempt
            result["clarification"] = applied_clarification

        return result

    except GraphInterrupt:
        # Przerwanie LangGraph (WF-3) musi przejść wyżej do runtime'u grafu
        raise
    except Exception as exc:
        error_msg = f"DiagnosisAgent error: {exc}"
        new_acl.append(
            acl(
                state,
                Performative.FAILURE,
                AgentName.DIAGNOSIS,
                AgentName.COORDINATOR,
                action="diagnosis_failed",
                protocol=Protocol.REQUEST,
                reason=error_msg,
            )
        )
        return {
            "error": error_msg,
            "acl_log": new_acl,
        }
