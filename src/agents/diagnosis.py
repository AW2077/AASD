"""Agent Diagnosta (DiagnosisAgent).

Realizuje scenariusze:
- WF-2: dopasowanie zadania w bazie wiedzy ('same' / 'variant' / 'none'),
  pobranie wzorca rozwiązania (`reference_solution`) i zdiagnozowanie miejsca
  oraz typu błędu w próbie studenta (z rozróżnieniem 'new_issue' i 'same_issue').
- WF-3: wykrycie niejasnej lub niepełnej próby studenta w `diagnosis_node`
  oraz wstrzymanie wykonania grafu w osobnym węźle `clarify_node` przez
  `interrupt()` (eliminuje ponowne wywołanie LLM podczas replayu LangGraph).
- WF-4: odczyt `reference_solution` przez DiagnosisAgent i przekazanie dalej
  wyłącznie pojęciowej diagnozy bez ujawniania wzorca ani wartości z klucza.
- WF-9: deterministyczne wyliczanie statusu 'solved' na podstawie podcelów
  zadania oraz wykrywania niewypełnionych miejsc/placeholderów.
- WF-10: bezpieczna obsługa błędów API/LLM z czytelnym komunikatem po polsku
  dla studenta i szczegółem technicznym tylko w logu/ACL.
"""

import logging
import re
from typing import Any, Literal

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import (
    get_reference_solution,
    match_task_in_bank,
    retrieve_knowledge,
)
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import AttemptStatus, DiagnosisResult
from src.schemas.state import GraphState

logger = logging.getLogger(__name__)

DEFAULT_DIAGNOSIS_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"
DEFAULT_CANDIDATE_THRESHOLD = 0.75
DEFAULT_MIN_MATERIAL_SIMILARITY = 0.30

_LEAK_PLACEHOLDER = "[ukryte wartości z klucza]"
_LEAK_GAP_RE = re.compile(r"^[\s,;:/–—\-→=>()\[\]]*$")

# Dopasowanie liczb ujemnych, wielocyfrowych oraz ułamków z zachowaniem znaku '-'
_MATH_NUM_RE = re.compile(r"(?<![A-Za-z\d_.,])-\d+(?:[.,]\d+)?" r"|(?<![A-Za-z\d_.,-])\d{2,}(?:[.,]\d+)?" r"|(?<![A-Za-z\d_.,-])\d+[.,]\d+")
_ALL_NUM_RE = re.compile(r"(?<![A-Za-z\d_.,])-\d+(?:[.,]\d+)?" r"|(?<![A-Za-z\d_.,-])\d+(?:[.,]\d+)?")

# Wyłącznie oczywiste placeholdery tekstowe (nie myli przedziałów [0, 1] ani macierzy)
_PLACEHOLDER_RE = re.compile(
    r"\[[^\]]*(?:wpisz|uzupe[łl]nij|wstaw|podaj|todo|tbd|klucz|brak|\.\.\.)[^\]]*\]" r"|\?\?\?" r"|<(?:wpisz|uzupe[łl]nij|wstaw|todo|tbd)[^>]*>",
    re.IGNORECASE,
)

_TRIVIAL_PHRASES = {
    "nie wiem",
    "nie rozumiem",
    "nie umiem",
    "pomocy",
    "pomoz",
    "pomóż",
    "jak to zrobic",
    "jak to zrobić",
}

_DIAGNOSIS_SYSTEM_PROMPT = """Jesteś Agentem Diagnostą (DiagnosisAgent) w systemie wspomagania nauki.
Twoim zadaniem jest porównanie próby studenta z treścią zadania, zatwierdzonym wzorcem
rozwiązania (`reference_solution`), materiałami wykładowymi oraz ewentualną poprzednią diagnozą.

Zasady wypełniania wyjścia:
1. `task_match` oraz `matched_task_id`:
   - `'same'`: zadanie studenta ma tę samą treść i dane co kandydat z banku (wpisz `matched_task_id` kandydata).
   - `'variant'`: zadanie realizuje ten sam schemat matematyczny, ale ma inne liczby lub dodatkowe podpunkty
     (wpisz `matched_task_id` kandydata).
   - `'none'`: brak odpowiednika w banku lub kandydat dotyczy innego problemu (ustaw `matched_task_id=null`).
2. `needs_clarification` i `clarification_question`:
   - Ustaw `needs_clarification=True`, `attempt_status='unclear'` i krótkie pytanie po polsku,
     jeśli student nie podał swojej próby, podał sam ogólnik albo zapis jest urwany/nieczytelny.
   - `clarification_question` może pytać WYŁĄCZNIE o wykonany krok, przyjęte założenie, użyty wzór
     lub miejsce utknięcia — NIGDY nie proś o podanie wyniku końcowego ani docelowej odpowiedzi.
   - Gdy można ocenić próbę (lub gdy student udzielił już doprecyzowania), ustaw
     `needs_clarification=False` i `clarification_question=null`.
3. `subgoals` i `evaluations` (uniwersalna rubryka kompletności):
   - W `subgoals` wypisz zwięźle (po 1 linijce) wszystkie niezależne podcele/podpunkty wynikające
     z treści zadania.
   - W `evaluations` oceń każdy podcel z `subgoals`:
     - `valid_method`: czy zastosowana metoda i rozumowanie są poprawne,
     - `complete_work`: czy pokazano pełne wymagane obliczenia/kroki pośrednie (nie sam wynik),
     - `has_placeholder_or_gap`: czy są niewypełnione miejsca, placeholdery lub pominięte kroki,
     - `has_final_answer`: czy podano jednoznaczną odpowiedź końcową dla tego podcelu.
   - Jeśli `needs_clarification=True`, ustaw `evaluations=[]` (nie `null`).
   - Jeśli zadanie nie ma wzorca (`task_match='none'`) lub jest wariantem (`'variant'`),
     rozwiąż je wewnętrznie krok po kroku przed oceną próby.
4. `attempt_status`, `error_location`, `error_description`:
   - `'solved'`: WYŁĄCZNIE gdy wszystkie podcele są poprawne, kompletne i bez luk/placeholderów
     (`error_location=null`, `error_description=null`).
   - `'same_issue'`: student powtarza ten sam błąd, który wskazano w poprzedniej diagnozie.
   - `'new_issue'`: pierwszy błąd lub luka w próbie (albo nowy błąd po poprawieniu poprzedniego).
     Wskaż PIERWSZY krok/podcel z problemem w `error_location` i opisz go w `error_description`.
5. Ochrona wzorca:
   - NIGDY nie wpisuj w `error_location` ani `error_description` żadnych liczb, wektorów, macierzy,
     współrzędnych ani wyników pośrednich pochodzących z wzorca lub własnych obliczeń.
     Opisuj błąd wyłącznie pojęciowo lub symbolicznie (bez ujawniania wartości liczbowych z klucza).
6. Formatowanie: nie używaj znaczników `\\(` ani `\\)` — wzory zapisuj w `$...$` lub prostym tekście."""


class _SubgoalEvaluation(BaseModel):
    """Ocena jednego podcelu zadania w próbie studenta."""

    subgoal: str = Field(description="Krótki opis jednego wymagania lub podpunktu z treści zadania.")
    valid_method: bool = Field(description="Czy metoda i rozumowanie studenta dla tego podcelu są poprawne.")
    complete_work: bool = Field(description="Czy pokazano pełne wymagane obliczenia/kroki pośrednie.")
    has_placeholder_or_gap: bool = Field(description="Czy występują puste miejsca, placeholdery lub pominięte kroki.")
    has_final_answer: bool = Field(description="Czy podano jednoznaczną odpowiedź końcową dla tego podcelu.")


class _DiagnosisLLMOutput(BaseModel):
    """Wewnętrzne wyjście LLM z rubryką podcelów przed deterministyczną walidacją `solved`."""

    task_match: Literal["same", "variant", "none"] = Field(description="Dopasowanie zadania do banku.")
    matched_task_id: str | None = Field(default=None, description="ID kandydata z banku lub null dla 'none'.")
    needs_clarification: bool = Field(default=False, description="Czy próba wymaga doprecyzowania.")
    clarification_question: str | None = Field(
        default=None,
        description="Krótkie pytanie o krok/założenie/miejsce utknięcia (NIGDY o wynik końcowy).",
    )
    subgoals: list[str] | None = Field(
        default=None,
        description="Lista niezależnych podcelów wyodrębnionych z treści zadania (lub [] / null przy needs_clarification=True).",
    )
    evaluations: list[_SubgoalEvaluation] | None = Field(
        default=None,
        description="Ocena każdego podcelu z listy `subgoals` (lub [] / null przy needs_clarification=True).",
    )
    attempt_status: AttemptStatus = Field(description="Wstępny status próby studenta.")
    error_location: str | None = Field(default=None, description="Pierwszy krok/podcel z błędem lub luką.")
    error_description: str | None = Field(
        default=None,
        description="Pojęciowy/symboliczny opis błędu bez liczb i wartości pośrednich z wzorca.",
    )


def _build_default_llm(model_name: str = DEFAULT_DIAGNOSIS_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Diagnosty."""
    return ChatGroq(model=model_name, temperature=0)


def _format_api_error(exc: Exception) -> str:
    """Mapuje wyjątek techniczny API na krótki, przyjazny komunikat dla studenta (WF-10)."""
    lowered = str(exc).lower()
    if "429" in lowered or "rate_limit" in lowered or "tokens per minute" in lowered:
        return "Chwilowo przekroczono limit zapytań API podczas analizy próby. Odczekaj chwilę i spróbuj ponownie."
    if "tool_use_failed" in lowered or "failed to parse tool call" in lowered:
        return "Nie udało się poprawnie odczytać odpowiedzi modelu podczas analizy. Spróbuj wysłać próbę ponownie."
    return "Wystąpił chwilowy problem techniczny podczas analizy próby. Spróbuj ponownie za chwilę."


def _normalize_tuples_in_place(text: str) -> str:
    """Normalizuje minus Unicode i rozdziela przecinki w krotkach (bez zmiany długości tekstu)."""
    normalized = text.replace("\u2212", "-")
    return re.sub(
        r"\((?:\s*-?\d+(?:\.\d+)?\s*,){2,}\s*-?\d+(?:\.\d+)?\s*\)",
        lambda m: m.group(0).replace(",", " "),
        normalized,
    )


def _extract_number_tokens(
    text: str,
    *,
    include_single_digits: bool = False,
) -> list[tuple[str, int, int]]:
    """Zwraca listę `(znormalizowana_liczba, start, end)` z zachowaniem znaku '-'."""
    normalized = _normalize_tuples_in_place(text)
    pattern = _ALL_NUM_RE if include_single_digits else _MATH_NUM_RE
    return [(m.group(0).replace(",", "."), m.start(), m.end()) for m in pattern.finditer(normalized)]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Zwraca zbiór sąsiednich par liczb (wykrywa wyciek wektorów/sekwencji ze wzorca)."""
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def find_leaked_reference_numbers(
    text: str,
    reference_text: str,
    allowed_context: str = "",
) -> tuple[list[str], list[str]]:
    """Wykrywa liczby i sekwencje liczb z wzorca użyte w tekście (eksportowane też dla VerifierAgent).

    Zwraca `(twarde_wycieki, ostrzezenia_jednocyfrowe)`:
    - twarde wycieki obejmują liczby ujemne, wielocyfrowe i ułamki nieobecne w `allowed_context`
      oraz pary sąsiednich liczb ze wzorca (nawet jeśli każda liczba osobno występuje w zadaniu);
    - nie włączać próby studenta do `allowed_context`, aby wykrywać potwierdzanie zgadniętych wartości.
    """
    if not text or not reference_text:
        return [], []

    ref_math = [tok for tok, _, _ in _extract_number_tokens(reference_text, include_single_digits=False)]
    allowed_math = [tok for tok, _, _ in _extract_number_tokens(allowed_context, include_single_digits=False)]
    text_math = [tok for tok, _, _ in _extract_number_tokens(text, include_single_digits=False)]

    isolated_leaks = set(ref_math) - set(allowed_math)
    leaked_bigrams = _bigrams(ref_math) - _bigrams(allowed_math)

    hard_leaks: set[str] = {tok for tok in text_math if tok in isolated_leaks}
    for i in range(len(text_math) - 1):
        pair = (text_math[i], text_math[i + 1])
        if pair in leaked_bigrams:
            hard_leaks.add(pair[0])
            hard_leaks.add(pair[1])

    ref_single = {tok for tok, _, _ in _extract_number_tokens(reference_text, include_single_digits=True) if len(tok.lstrip("-")) == 1 and "." not in tok}
    allowed_single = {tok for tok, _, _ in _extract_number_tokens(allowed_context, include_single_digits=True) if len(tok.lstrip("-")) == 1 and "." not in tok}
    text_single = {tok for tok, _, _ in _extract_number_tokens(text, include_single_digits=True) if len(tok.lstrip("-")) == 1 and "." not in tok}
    single_warnings = sorted((ref_single - allowed_single) & text_single)

    return sorted(hard_leaks), single_warnings


def redact_leaked_reference_text(
    text: str | None,
    reference_text: str,
    allowed_context: str = "",
) -> tuple[str | None, list[str], list[str]]:
    """Zastępuje w tekście liczby i ciągi liczbowe wycieknięte ze wzorca placeholderem."""
    if not text or not reference_text:
        return text, [], []

    ref_math = [tok for tok, _, _ in _extract_number_tokens(reference_text, include_single_digits=False)]
    allowed_math = [tok for tok, _, _ in _extract_number_tokens(allowed_context, include_single_digits=False)]
    isolated_leaks = set(ref_math) - set(allowed_math)
    leaked_bigrams = _bigrams(ref_math) - _bigrams(allowed_math)

    matches = _extract_number_tokens(text, include_single_digits=False)
    flagged = [False] * len(matches)
    hard_leaks: set[str] = set()

    for idx, (tok, _, _) in enumerate(matches):
        if tok in isolated_leaks:
            flagged[idx] = True
            hard_leaks.add(tok)
        if idx + 1 < len(matches):
            pair = (tok, matches[idx + 1][0])
            if pair in leaked_bigrams:
                flagged[idx] = True
                flagged[idx + 1] = True
                hard_leaks.update(pair)

    _, single_warnings = find_leaked_reference_numbers(text, reference_text, allowed_context)
    if not any(flagged):
        return text, [], single_warnings

    raw_spans = [(matches[i][1], matches[i][2]) for i, is_bad in enumerate(flagged) if is_bad]
    merged: list[list[int]] = [[raw_spans[0][0], raw_spans[0][1]]]
    for start, end in raw_spans[1:]:
        if _LEAK_GAP_RE.match(text[merged[-1][1] : start]):
            merged[-1][1] = end
        else:
            merged.append([start, end])

    redacted = text
    for start, end in reversed(merged):
        redacted = f"{redacted[:start]}{_LEAK_PLACEHOLDER}{redacted[end:]}"

    return redacted, sorted(hard_leaks), single_warnings


def _quick_clarity_question(task_text: str, student_attempt: str) -> str | None:
    """Szybka heurystyka wyłapująca puste lub trywialne próby bez wywołania LLM (WF-3)."""
    combined = f"{task_text} {student_attempt}".strip()
    if len(combined) < 15:
        return "Podaj proszę pełną treść zadania oraz swój dotychczasowy krok lub założenie."

    attempt_clean = student_attempt.strip()
    if len(attempt_clean) < 8:
        return (
            "Widzę treść zadania, ale brakuje Twojej próby rozwiązania. Napisz proszę, od jakiego pojęcia lub kroku zaczynasz i w którym miejscu się "
            "zatrzymałeś."
        )

    if attempt_clean.lower().rstrip(".!?") in _TRIVIAL_PHRASES:
        return "Napisz proszę, od jakiego kroku lub założenia próbujesz zacząć albo który fragment treści sprawia Ci największą trudność."
    return None


def _is_fully_solved(out: _DiagnosisLLMOutput, student_attempt: str) -> tuple[bool, str | None]:
    """Deterministycznie sprawdza, czy próba spełnia warunki statusu `solved` (WF-9)."""
    if out.needs_clarification:
        return False, "Próba wymaga jeszcze doprecyzowania."
    if _PLACEHOLDER_RE.search(student_attempt):
        return False, "Próba zawiera niewypełnione miejsca lub placeholdery zamiast konkretnych obliczeń."

    subgoals = out.subgoals or []
    evaluations = out.evaluations or []
    if not evaluations:
        return False, "Brak potwierdzonego pokrycia wymaganych podcelów zadania."
    if subgoals and len(evaluations) < len(subgoals):
        return False, "Nie wszystkie podcele zadania zostały kompletnie rozwiązane."

    for ev in evaluations:
        if ev.has_placeholder_or_gap or not ev.complete_work:
            return False, f"Podcel „{ev.subgoal}” nie zawiera kompletnych obliczeń pośrednich lub ma luki."
        if not ev.valid_method:
            return False, f"Metoda zastosowana dla podcelu „{ev.subgoal}” wymaga poprawy."
        if not ev.has_final_answer:
            return False, f"Dla podcelu „{ev.subgoal}” brakuje jednoznacznej odpowiedzi końcowej."

    return True, None


def _format_previous_diagnosis(prev: DiagnosisResult | dict[str, Any] | None) -> str:
    """Formatuje poprzednią diagnozę ze stanu grafu na potrzeby wykrycia 'same_issue'."""
    if prev is None:
        return "(brak — to pierwsza próba w sesji)"
    data = prev.model_dump() if isinstance(prev, BaseModel) else dict(prev)
    return f"status={data.get('attempt_status')}, miejsce={data.get('error_location')}, opis={data.get('error_description')}"


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _failure(
    state: GraphState,
    new_acl: list[ACLMessage],
    exc: Exception,
    action: str,
) -> dict[str, Any]:
    """Loguje szczegół techniczny lokalnie/w ACL i zwraca bezpieczny komunikat do UI (WF-10)."""
    user_msg = _format_api_error(exc)
    tech_msg = f"DiagnosisAgent error: {exc}"
    logger.warning(tech_msg)
    new_acl.append(
        acl(
            state,
            Performative.FAILURE,
            AgentName.DIAGNOSIS,
            AgentName.COORDINATOR,
            action=action,
            protocol=Protocol.REQUEST,
            reason=user_msg,
            technical_reason=tech_msg,
        )
    )
    return {"error": user_msg, "acl_log": new_acl}


def clarify_node(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: wstrzymuje graf (`interrupt`) i dopisuje doprecyzowanie studenta (WF-3).

    Celowo nie wykonuje żadnych wywołań LLM ani ChromaDB, dzięki czemu wznowienie
    przez `Command(resume=...)` jest w 100% deterministyczne.
    """
    diagnosis = state.get("diagnosis")
    question = _read_field(diagnosis, "clarification_question") or "Doprecyzuj proszę swój dotychczasowy krok lub założenie."
    current_attempt = (state.get("attempt") or "").strip()

    new_acl: list[ACLMessage] = [
        acl(
            state,
            Performative.QUERY_REF,
            AgentName.DIAGNOSIS,
            AgentName.STUDENT,
            action="request_clarification",
            protocol=Protocol.QUERY,
            question=question,
        )
    ]

    user_reply = interrupt(
        {
            "agent": AgentName.DIAGNOSIS.value,
            "workflow": "WF-3",
            "question": question,
        }
    )

    clarified_text = str(user_reply).strip()
    enriched_attempt = f"{current_attempt}\n\nDoprecyzowanie studenta:\n{clarified_text}".strip() if current_attempt else clarified_text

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

    return {
        "attempt": enriched_attempt,
        "clarification": clarified_text,
        "acl_log": new_acl,
    }


def diagnosis_node(
    state: GraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Węzeł LangGraph dla Agenta Diagnosty (WF-2, WF-3, WF-4, WF-9, WF-10).

    Nie wywołuje `interrupt()` bezpośrednio — jeśli wymagane jest doprecyzowanie,
    zwraca `attempt_status='unclear'` oraz `diagnosis.needs_clarification=True`,
    co graf kieruje do `clarify_node`.
    """
    configurable = (config or {}).get("configurable", {})
    candidate_threshold = float(configurable.get("candidate_threshold", DEFAULT_CANDIDATE_THRESHOLD))
    min_material_similarity = float(configurable.get("min_material_similarity", DEFAULT_MIN_MATERIAL_SIMILARITY))
    requested_course_id = (str(state.get("course_id") or configurable.get("course_id") or "")).strip().lower() or None

    task_text = (state.get("task") or "").strip()
    student_attempt = (state.get("attempt") or "").strip()
    prev_diagnosis = state.get("diagnosis")
    clarified_once = bool((state.get("clarification") or "").strip())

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
            clarified=clarified_once,
        )
    ]

    try:
        # --- WF-3 (szybka ścieżka): brak próby lub ogólnik bez wywoływania LLM i ChromaDB ---
        if not clarified_once:
            quick_question = _quick_clarity_question(task_text, student_attempt)
            if quick_question is not None:
                clarify_diag = DiagnosisResult(
                    task_match="none",
                    matched_task_id=None,
                    attempt_status="unclear",
                    error_location=None,
                    error_description=None,
                    needs_clarification=True,
                    clarification_question=quick_question,
                )
                new_acl.append(
                    acl(
                        state,
                        Performative.INFORM,
                        AgentName.DIAGNOSIS,
                        AgentName.COORDINATOR,
                        action="clarification_needed",
                        protocol=Protocol.REQUEST,
                        question=quick_question,
                    )
                )
                return {
                    "attempt_status": "unclear",
                    "diagnosis": clarify_diag,
                    "has_reference": False,
                    "error": None,
                    "acl_log": new_acl,
                }

        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        target_collection: Collection = configurable.get("collection") or get_chroma_collection()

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
                query=search_query,
                course_id=requested_course_id,
            )
        )

        matched_tasks = match_task_in_bank(
            task_query=search_query,
            requester=AgentName.DIAGNOSIS,
            top_k=3,
            course_id=requested_course_id,
            collection=target_collection,
        )
        top_candidate = matched_tasks[0] if matched_tasks and matched_tasks[0].similarity >= candidate_threshold else None
        candidate_task_id = top_candidate.task_id if top_candidate else None
        effective_course_id = requested_course_id or (top_candidate.course_id if top_candidate else None)

        ref_chunks = (
            get_reference_solution(
                task_id=candidate_task_id,
                requester=AgentName.DIAGNOSIS,
                course_id=effective_course_id,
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
            course_id=effective_course_id,
            min_similarity=min_material_similarity,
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
                course_id=effective_course_id,
                has_reference_solution=bool(reference_text),
                theory_chunks_count=len(theory_hits),
            )
        )

        # --- WF-2 + WF-3 + WF-4 + WF-9: Ustrukturyzowana diagnoza z rubryką podcelów ---
        candidate_block = (
            f"ID: {top_candidate.task_id} | źródło: {top_candidate.source_file} "
            f"({top_candidate.slide_or_page}) | podobieństwo wektorowe: {top_candidate.similarity:.3f}\n"
            f"Treść z banku:\n{top_candidate.text}"
            if top_candidate
            else "(brak kandydata w banku zadań powyżej progu podobieństwa — ustaw task_match='none')"
        )
        clarify_note = "\nUWAGA: Student udzielił już doprecyzowania powyżej — nie żądaj kolejnego (`needs_clarification=False`)." if clarified_once else ""
        human_prompt = (
            f"Poprzednia diagnoza w tej sesji:\n{_format_previous_diagnosis(prev_diagnosis)}\n\n"
            f"Treść zadania od studenta:\n{task_text or '(zawarta w próbie)'}\n\n"
            f"Najlepszy kandydat z banku zadań:\n{candidate_block}\n\n"
            f"Zatwierdzone rozwiązanie wzorcowe kandydata (TYLKO do wewnętrznej weryfikacji WF-4):\n"
            f"{reference_text or '(brak wzorca w bazie — zweryfikuj samodzielnie)'}\n\n"
            f"Powiązane fragmenty wykładu:\n{theory_context or '(brak)'}\n\n"
            f"Próba rozwiązania studenta:\n{student_attempt}"
            f"{clarify_note}"
        )

        llm_out: _DiagnosisLLMOutput = llm.with_structured_output(_DiagnosisLLMOutput).invoke(
            [
                SystemMessage(content=_DIAGNOSIS_SYSTEM_PROMPT),
                HumanMessage(content=human_prompt),
            ]
        )

        # Wymuszenie spójności dopasowania zadania z wynikiem wyszukiwania
        if top_candidate is None or not candidate_task_id:
            task_match: Literal["same", "variant", "none"] = "none"
            matched_task_id: str | None = None
        else:
            task_match = llm_out.task_match
            matched_task_id = candidate_task_id if task_match in ("same", "variant") else None

        has_reference = bool(reference_text) and task_match != "none"

        # Sprawdzenie potrzeby doprecyzowania (WF-3) — bez wywoływania interrupt() tutaj
        needs_clarification = bool(llm_out.needs_clarification and not clarified_once)
        if needs_clarification:
            question = (llm_out.clarification_question or "").strip() or "Opisz proszę swój dotychczasowy krok lub przyjęte założenie."
            clarify_diag = DiagnosisResult(
                task_match=task_match,
                matched_task_id=matched_task_id,
                attempt_status="unclear",
                error_location=None,
                error_description=None,
                needs_clarification=True,
                clarification_question=question,
            )
            new_acl.append(
                acl(
                    state,
                    Performative.INFORM,
                    AgentName.DIAGNOSIS,
                    AgentName.COORDINATOR,
                    action="clarification_needed",
                    protocol=Protocol.REQUEST,
                    question=question,
                    task_match=task_match,
                    matched_task_id=matched_task_id,
                )
            )
            return {
                "attempt_status": "unclear",
                "diagnosis": clarify_diag,
                "has_reference": has_reference,
                "error": None,
                "acl_log": new_acl,
            }

        # Deterministyczna walidacja statusu 'solved' (WF-9)
        attempt_status: AttemptStatus = llm_out.attempt_status
        error_location = (llm_out.error_location or "").strip() or None
        error_description = (llm_out.error_description or "").strip() or None

        is_solved, fail_reason = _is_fully_solved(llm_out, student_attempt)
        if attempt_status == "solved" and not is_solved:
            attempt_status = "new_issue"
            error_location = error_location or "niepełne rozwiązanie"
            error_description = error_description or fail_reason or "Rozwiązanie jest niekompletne."
        elif attempt_status == "solved":
            error_location = None
            error_description = None

        # Deterministyczny filtr wycieku liczb/wektorów z wzorca (WF-4)
        # Nie włączamy `student_attempt` do `allowed_context`, żeby nie potwierdzać zgadniętych wartości.
        redacted_leaks: list[str] = []
        single_warnings: list[str] = []
        if reference_text:
            error_location, loc_leaks, loc_single = redact_leaked_reference_text(
                error_location,
                reference_text,
                allowed_context=task_text,
            )
            error_description, desc_leaks, desc_single = redact_leaked_reference_text(
                error_description,
                reference_text,
                allowed_context=task_text,
            )
            redacted_leaks = sorted(set(loc_leaks) | set(desc_leaks))
            single_warnings = sorted(set(loc_single) | set(desc_single))
            if single_warnings:
                logger.warning("DiagnosisAgent: potencjalne jednocyfrowe wartości ze wzorca w diagnozie: %s", single_warnings)

        diagnosis = DiagnosisResult(
            task_match=task_match,
            matched_task_id=matched_task_id,
            attempt_status=attempt_status,
            error_location=error_location,
            error_description=error_description,
            needs_clarification=False,
            clarification_question=None,
        )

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
                subgoals_count=len(llm_out.subgoals or []),
                leaked_numbers_redacted=len(redacted_leaks),
                single_digit_leak_warnings=single_warnings,
            )
        )

        return {
            "attempt_status": diagnosis.attempt_status,
            "diagnosis": diagnosis,
            "has_reference": has_reference,
            "error": None,
            "acl_log": new_acl,
        }

    except GraphInterrupt:
        raise
    except Exception as exc:
        return _failure(state, new_acl, exc, "diagnosis_failed")
