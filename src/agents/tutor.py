"""Agent Doradca (TutorAgent).

Realizuje scenariusze:
- WF-4/WF-5: generowanie JEDNEJ wskazówki na poziomie 1–3 (``state["help_level"]``)
  z cytowaniem pliku i slajdu/strony z zatwierdzonych materiałów wykładowych.
  Doradca nie ma dostępu do ``reference_solution`` (blokada w retrieverze) –
  wskazówkę buduje wyłącznie z diagnozy i materiałów.
- WF-5: poprawianie szkicu odrzuconego przez Weryfikatora (``review_notes``).
- WF-9: podsumowanie sesji po rozwiązaniu zadania (``attempt_status == 'solved'``).
- WF-10: bezpieczna obsługa błędów (brak materiałów, blokada poziomu 3 bez wzorca,
  awaria API/LLM) z zapisem ``error`` oraz ``Performative.FAILURE``.

Doradca tylko PROPONUJE szkic (``hint_draft``). Zatwierdza go wyłącznie Weryfikator,
a licznik ``rejection_count`` i eskalację po ``MAX_REJECTIONS`` prowadzi Koordynator.
"""

from typing import Any

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import RetrievedChunk, retrieve_knowledge
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import Citation, HelpLevel, HintDraft, SessionSummary
from src.schemas.state import GraphState

DEFAULT_TUTOR_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"

_NO_REFERENCE_LEVEL3_MESSAGE = (
    "Dla tego zadania nie ma zatwierdzonego wzorca rozwiązania w bazie wiedzy, więc nie mogę "
    "bezpiecznie podać szczegółowej wskazówki (poziom 3). Możesz poprosić o wskazówkę na "
    "poziomie 1–2 albo zgłosić zadanie prowadzącemu, aby dodał je do bazy."
)
_NO_MATERIALS_MESSAGE = (
    "Nie znalazłem zatwierdzonych materiałów wykładowych pasujących do tego zadania, więc nie mogę przygotować wskazówki z cytowanym źródłem."
)

_LEVEL_INSTRUCTIONS: dict[int, str] = {
    1: (
        "POZIOM 1 – naprowadzenie: wskaż tylko kierunek (jakiego pojęcia lub kryterium z wykładu "
        "dotyczy zadanie i gdzie student ma szukać błędu). Nie podawaj wzorów ani obliczeń. "
        "Najlepiej zadaj jedno pytanie naprowadzające."
    ),
    2: (
        "POZIOM 2 – konkretna wskazówka: nazwij metodę lub wzór z wykładu i powiedz, jaki rodzaj kroku "
        "student powinien wykonać teraz (bez podstawiania liczb z zadania i bez wyniku kroku)."
    ),
    3: (
        "POZIOM 3 – szczegółowe wsparcie: rozpisz procedurę następnego kroku punkt po punkcie, ogólnie, "
        "na symbolach lub opisie słownym. NIE podstawiaj liczb z zadania, NIE podawaj wyników pośrednich "
        "ani końcowego wyniku — ostatni krok obliczeń zostaw studentowi."
    ),
}

_TUTOR_SYSTEM_PROMPT = """Jesteś Agentem Doradcą (TutorAgent) w systemie wspomagania nauki. Piszesz po polsku
JEDNĄ wskazówkę dla studenta, który utknął przy zadaniu.

Zasady:
1. Wskazówka musi odpowiadać żądanemu poziomowi pomocy (opisanemu w wiadomości użytkownika).
2. Opieraj się WYŁĄCZNIE na diagnozie błędu oraz na ponumerowanych fragmentach materiałów wykładowych.
   Nie zakładaj, że znasz poprawne rozwiązanie zadania i NIE podawaj wyniku końcowego ani gotowego
   rozwiązania — nawet jeśli potrafisz je obliczyć.
3. Odwołuj się do materiałów: w `source_ids` wpisz numery fragmentów, na których oparłeś wskazówkę
   (co najmniej jeden). Nie wymyślaj źródeł spoza listy.
4. Nie powtarzaj wskazówek, które student już dostał (lista w wiadomości) — idź krok dalej lub zmień ujęcie.
5. Jeśli otrzymasz uwagi Weryfikatora do poprzedniego szkicu, popraw dokładnie wskazane problemy.
6. Pisz zwięźle (2–5 zdań), zwracaj się do studenta bezpośrednio."""

_SUMMARY_SYSTEM_PROMPT = """Jesteś Agentem Doradcą (TutorAgent). Student właśnie poprawnie rozwiązał zadanie.
Napisz po polsku krótkie podsumowanie sesji (3–6 zdań): jakie błędy się pojawiły, jak student do
rozwiązania doszedł i co warto powtórzyć. W `key_concepts` wymień pojęcia z podanych materiałów
wykładowych, które student powinien utrwalić (maks. 5). Nie wymyślaj pojęć spoza materiałów."""


class _HintLLMOutput(BaseModel):
    """Wewnętrzny schemat LLM: źródła wskazywane numerami, by cytaty nie mogły być zmyślone."""

    text: str = Field(description="Jedna wskazówka dla studenta na żądanym poziomie; bez gotowego rozwiązania i wyniku.")
    source_ids: list[int] = Field(
        min_length=1,
        description="Numery fragmentów materiałów (z listy w prompcie), na których oparto wskazówkę; co najmniej jeden.",
    )


def _build_default_llm(model_name: str = DEFAULT_TUTOR_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Doradcy."""
    return ChatGroq(model=model_name, temperature=0.2)


def _format_materials(chunks: list[RetrievedChunk]) -> str:
    return "\n".join(f"[{i}] ({c.source_file}, {c.slide_or_page}): {c.text}" for i, c in enumerate(chunks, start=1))


def _previous_hints(state: GraphState) -> list[str]:
    return [entry.hint for entry in state.get("session_history", []) if entry.hint]


def _failure(
    state: GraphState,
    new_acl: list[ACLMessage],
    error_msg: str,
    action: str,
    *,
    receiver: AgentName = AgentName.COORDINATOR,
) -> dict[str, Any]:
    """WF-10: zapis błędu w stanie i komunikat FAILURE w logu ACL."""
    new_acl.append(
        acl(
            state,
            Performative.FAILURE,
            AgentName.TUTOR,
            receiver,
            action=action,
            protocol=Protocol.REQUEST,
            reason=error_msg,
        )
    )
    return {"error": error_msg, "hint_draft": None, "acl_log": new_acl}


def tutor_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: szkic wskazówki (WF-4, WF-5, WF-10).

    Zwraca ``hint_draft`` do oceny przez VerifierAgent albo ``error`` (WF-10).
    """
    configurable = (config or {}).get("configurable", {})
    help_level: HelpLevel = state.get("help_level", 1)
    diagnosis = state.get("diagnosis")
    task_text = (state.get("task") or "").strip()
    review_notes = (state.get("review_notes") or "").strip() or None
    previous_draft = state.get("hint_draft")

    new_acl: list[ACLMessage] = [
        acl(
            state,
            Performative.REQUEST,
            AgentName.COORDINATOR,
            AgentName.TUTOR,
            action="write_hint",
            protocol=Protocol.REQUEST,
            help_level=help_level,
            revision=bool(review_notes),
        )
    ]

    try:
        if diagnosis is None:
            return _failure(state, new_acl, "TutorAgent error: brak diagnozy w stanie sesji.", "hint_failed")

        # WF-5 / WF-10: poziom 3 wymaga zatwierdzonego wzorca (Doradca go nie widzi, ale wie z diagnozy,
        # czy Diagnosta znalazł zadanie w banku). Bez wzorca – eskalacja zamiast zgadywania.
        if help_level == 3 and diagnosis.task_match == "none":
            return _failure(state, new_acl, _NO_REFERENCE_LEVEL3_MESSAGE, "hint_blocked_no_reference")

        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        collection: Collection = configurable.get("collection") or get_chroma_collection()

        # --- Materiały wykładowe (Doradca: tylko doc_type='material', bez reference_solution – WF-4) ---
        search_query = " ".join(filter(None, [task_text, diagnosis.error_description or ""]))
        new_acl.append(
            acl(
                state,
                Performative.QUERY_REF,
                AgentName.TUTOR,
                AgentName.KNOWLEDGE_BASE,
                action="retrieve_materials",
                protocol=Protocol.QUERY,
                query=search_query[:300],
            )
        )
        chunks = retrieve_knowledge(
            query=search_query,
            requester=AgentName.TUTOR,
            top_k=4,
            doc_types=["material"],
            collection=collection,
        )
        new_acl.append(
            acl(
                state,
                Performative.INFORM,
                AgentName.KNOWLEDGE_BASE,
                AgentName.TUTOR,
                action="knowledge_base_context",
                protocol=Protocol.QUERY,
                chunks_count=len(chunks),
            )
        )
        if not chunks:
            return _failure(state, new_acl, _NO_MATERIALS_MESSAGE, "hint_failed_no_materials")

        # --- Generowanie wskazówki ---
        revision_block = ""
        if review_notes:
            revision_block = (
                f"\n\nPoprzedni szkic został ODRZUCONY przez Weryfikatora.\n"
                f"Poprzedni szkic: {previous_draft.text if previous_draft else '(brak)'}\n"
                f"Uwagi Weryfikatora: {review_notes}\nPopraw szkic zgodnie z uwagami."
            )
        previous = _previous_hints(state)
        previous_block = "\n".join(f"- {h}" for h in previous) if previous else "(brak)"
        human_prompt = (
            f"{_LEVEL_INSTRUCTIONS[help_level]}\n\n"
            f"Treść zadania:\n{task_text or '(zawarta w próbie)'}\n\n"
            f"Próba studenta:\n{state.get('attempt') or '(brak)'}\n\n"
            f"Diagnoza: miejsce błędu: {diagnosis.error_location or '(nie wskazano)'}; "
            f"opis: {diagnosis.error_description or '(brak)'}; status próby: {diagnosis.attempt_status}\n\n"
            f"Dotychczasowe wskazówki dla studenta:\n{previous_block}\n\n"
            f"Materiały wykładowe:\n{_format_materials(chunks)}"
            f"{revision_block}"
        )
        draft_out: _HintLLMOutput = llm.with_structured_output(_HintLLMOutput).invoke(
            [SystemMessage(content=_TUTOR_SYSTEM_PROMPT), HumanMessage(content=human_prompt)]
        )

        # Cytaty budujemy z metadanych faktycznie pobranych fragmentów (nigdy z tekstu LLM).
        valid_ids = sorted({i for i in draft_out.source_ids if 1 <= i <= len(chunks)})
        if not valid_ids:
            return _failure(state, new_acl, "TutorAgent error: model nie wskazał żadnego istniejącego źródła.", "hint_failed")
        citations: list[Citation] = []
        for i in valid_ids:
            citation = chunks[i - 1].to_citation()
            if citation not in citations:
                citations.append(citation)

        hint_draft = HintDraft(level=help_level, text=draft_out.text.strip(), citations=citations)
        new_acl.append(
            acl(
                state,
                Performative.PROPOSE,
                AgentName.TUTOR,
                AgentName.VERIFIER,
                action="verify_hint",
                protocol=Protocol.PROPOSE,
                hint_draft=hint_draft.model_dump(mode="json"),
            )
        )
        return {"hint_draft": hint_draft, "error": None, "acl_log": new_acl}

    except Exception as exc:
        return _failure(state, new_acl, f"TutorAgent error: {exc}", "hint_failed")


def forward_hint(state: GraphState) -> dict[str, Any]:
    """Przekazuje zatwierdzoną wskazówkę Koordynatorowi (INFORM po ACCEPT_PROPOSAL)."""
    approved = state.get("approved_hint")
    return {
        "acl_log": [
            acl(
                state,
                Performative.INFORM,
                AgentName.TUTOR,
                AgentName.COORDINATOR,
                action="HintResponse",
                protocol=Protocol.REQUEST,
                hint=approved.model_dump(mode="json") if approved else None,
            )
        ]
    }


def summary_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: podsumowanie sesji po rozwiązaniu zadania (WF-9, WF-10)."""
    configurable = (config or {}).get("configurable", {})
    task_text = (state.get("task") or "").strip()
    history = state.get("session_history", [])

    new_acl: list[ACLMessage] = [
        acl(
            state,
            Performative.REQUEST,
            AgentName.COORDINATOR,
            AgentName.TUTOR,
            action="summarize_session",
            protocol=Protocol.REQUEST,
        )
    ]
    try:
        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        collection: Collection = configurable.get("collection") or get_chroma_collection()

        chunks = retrieve_knowledge(
            query=task_text or (state.get("attempt") or ""),
            requester=AgentName.TUTOR,
            top_k=4,
            doc_types=["material"],
            collection=collection,
        )
        steps = "\n".join(
            f"{n}. status={e.attempt_status}, poziom pomocy={e.help_level}, wskazówka={e.hint or '(brak)'}" for n, e in enumerate(history, start=1)
        )
        human_prompt = (
            f"Treść zadania:\n{task_text or '(brak)'}\n\n"
            f"Przebieg sesji:\n{steps or '(student rozwiązał zadanie bez wskazówek)'}\n\n"
            f"Ostatnia (poprawna) próba studenta:\n{state.get('attempt') or '(brak)'}\n\n"
            f"Materiały wykładowe:\n{_format_materials(chunks) if chunks else '(brak)'}"
        )
        summary: SessionSummary = llm.with_structured_output(SessionSummary).invoke(
            [SystemMessage(content=_SUMMARY_SYSTEM_PROMPT), HumanMessage(content=human_prompt)]
        )
        new_acl.append(
            acl(
                state,
                Performative.INFORM,
                AgentName.TUTOR,
                AgentName.COORDINATOR,
                action="SessionSummary",
                protocol=Protocol.REQUEST,
                summary=summary.model_dump(mode="json"),
            )
        )
        return {"summary": summary, "error": None, "acl_log": new_acl}
    except Exception as exc:
        error_msg = f"TutorAgent error (podsumowanie): {exc}"
        result = _failure(state, new_acl, error_msg, "summary_failed")
        result.pop("hint_draft")
        return result
