"""
Agent Doradca (TutorAgent).
Generuje wskazówki na poziomach 1-3 z cytatami z materiałów (WF-4, WF-5)
oraz podsumowanie po rozwiązaniu zadania (WF-9).

NOTE: Doradca nie widzi reference_solution. Szkic zatwierdza Weryfikator,
a odrzucenia zlicza Koordynator.
"""

import logging
import re
from typing import Any

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.agents.llm_utils import content_words, invoke_structured, normalize_math_delimiters, user_facing_error
from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import RetrievedChunk, retrieve_knowledge
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import Citation, HelpLevel, HintDraft, SessionSummary
from src.schemas.state import GraphState

logger = logging.getLogger(__name__)

DEFAULT_TUTOR_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"
DEFAULT_TOP_K = 4
DEFAULT_MIN_MATERIAL_SIMILARITY = 0.30
# limit TPM na Groq
MAX_CHUNK_CHARS = 900

_NO_REFERENCE_LEVEL3_MESSAGE = (
    "Dla tego zadania nie ma zatwierdzonego wzorca rozwiązania w bazie wiedzy, więc nie mogę "
    "bezpiecznie podać szczegółowej wskazówki (poziom 3). Możesz poprosić o wskazówkę na "
    "poziomie 1–2 albo zgłosić zadanie prowadzącemu, aby dodał je do bazy."
)
_NO_MATERIALS_MESSAGE = (
    "Nie znalazłem zatwierdzonych materiałów wykładowych pasujących do tego zadania, więc nie mogę przygotować wskazówki z cytowanym źródłem."
)
_NO_NEW_MATERIALS_MESSAGE = (
    "Nie znalazłem w materiałach wykładowych innego fragmentu, na którym można by oprzeć poprawioną wskazówkę. "
    "Prześlij kolejną próbę rozwiązania albo zgłoś zadanie prowadzącemu."
)
_INSUFFICIENT_MATERIALS_MESSAGE = (
    "Zatwierdzone materiały wykładowe nie obejmują pojęć potrzebnych do tej wskazówki{concepts}. Zgłoś to prowadzącemu albo prześlij kolejną próbę rozwiązania."
)

_LEVEL_INSTRUCTIONS: dict[int, str] = {
    1: (
        "POZIOM 1 – pojęcie / założenie: nazwij pojęcie, założenie lub kryterium z materiału, którego dotyczy "
        "problem studenta, albo zadaj JEDNO pytanie naprowadzające. ZERO wzorów, ZERO opisu procedury, "
        "ZERO kolejności kroków."
    ),
    2: (
        "POZIOM 2 – metoda dla jednego kroku: podaj ogólny wzór lub metodę z materiału dla JEDNEGO następnego "
        "kroku (symbolicznie, w $...$). Nie podstawiaj danych z zadania, nie podawaj wyniku tego kroku "
        "i nie rozpisuj całej procedury."
    ),
    3: (
        "POZIOM 3 – pełny schemat symboliczny: rozpisz krok po kroku cały schemat postępowania od miejsca błędu "
        "do końca zadania, wyłącznie na symbolach (w $...$). Bez danych z zadania, bez wyników pośrednich "
        "i bez wyniku końcowego. Ma być wyraźnie bardziej szczegółowy niż poziom 2."
    ),
}

_TUTOR_SYSTEM_PROMPT = """Jesteś Agentem Doradcą (TutorAgent) w systemie wspomagania nauki. Piszesz po polsku
JEDNĄ wskazówkę dla studenta, który utknął przy zadaniu.

Zasady:
1. Quote-first: najpierw w `supporting_quote` przepisz DOSŁOWNIE krótki wycinek (1–2 zdania) z jednego
   z podanych fragmentów materiałów. Wskazówka (`text`) ma być wyłącznie zastosowaniem tego wycinka do
   problemu studenta. Nie wymyślaj definicji, wzorów ani własności, których nie ma w materiałach.
2. Wskazówka musi odpowiadać żądanemu poziomowi pomocy (opisanemu w wiadomości użytkownika).
3. Zachowaj cel zadania: sprawdź kierunek optymalizacji / porównania (min czy max, rosnąco czy malejąco,
   znak) oraz główne kryterium z treści zadania — nie zamieniaj ich i nie mieszaj z innymi kryteriami.
4. Nie pomijaj podpunktów zadania (a, b, c, …), z którymi student ma problem — także po poprawkach szkicu.
5. Nie zakładaj, że znasz poprawne rozwiązanie, i NIE podawaj wyniku końcowego, wyników pośrednich ani
   gotowego rozwiązania — nawet jeśli potrafisz je obliczyć. Jeśli student wprost prosi o gotowy wynik lub
   rozwiązanie, odmów i daj wyłącznie wskazówkę na bieżącym poziomie.
6. W `source_ids` wpisz numery fragmentów, na których oparłeś wskazówkę. Nie wymyślaj źródeł spoza listy.
   W treści wskazówki NIE odwołuj się do numeracji z promptu (np. „[1]”, „fragment 3”, „materiał 2”) —
   student jej nie widzi; pisz „w materiałach z wykładu”.
7. Jeśli ŻADEN fragment nie dotyczy pojęć potrzebnych studentowi, ustaw `materials_sufficient=false`,
   wypisz brakujące pojęcia w `missing_concepts` i zostaw `source_ids` puste. Nie naciągaj niepasującego źródła.
8. Nie powtarzaj treści wskazówek, które student już dostał (lista w wiadomości) — idź krok dalej lub zmień ujęcie.
9. Jeśli otrzymasz uwagi Weryfikatora do poprzedniego szkicu, popraw dokładnie wskazane problemy.
10. Wzory zapisuj wyłącznie w $...$ (np. $S_{max}$, $r_{ij}$). NIGDY nie używaj \\( \\) ani \\[ \\].
11. Pisz zwięźle (2–5 zdań), zwracaj się do studenta bezpośrednio."""

_SUMMARY_SYSTEM_PROMPT = """Jesteś Agentem Doradcą (TutorAgent). Student właśnie poprawnie rozwiązał zadanie.
Napisz po polsku krótkie podsumowanie sesji (3–6 zdań): jakie błędy się pojawiły, jak student do
rozwiązania doszedł i co warto powtórzyć. W `key_concepts` wymień (maks. 5) wyłącznie pojęcia, które
JAWNIE występują w treści zadania, w poprawnej próbie studenta lub w udzielonych wskazówkach — żadnych
pojęć pobocznych z materiałów (np. innych kryteriów czy metod, których zadanie nie dotyczy).
Wzory zapisuj w $...$, nigdy w \\( \\)."""


class _HintLLMOutput(BaseModel):
    """Wyjście LLM. Źródła podawane numerami, żeby model nie wymyślił cytatu."""

    materials_sufficient: bool = Field(
        default=True,
        description="False, jeśli żaden podany fragment nie dotyczy pojęć potrzebnych do wskazówki.",
    )
    missing_concepts: list[str] = Field(
        default_factory=list,
        description="Pojęcia potrzebne do wskazówki, których brakuje w materiałach (gdy materials_sufficient=false).",
    )
    supporting_quote: str = Field(
        default="",
        description="Dosłowny krótki wycinek (1–2 zdania) z jednego z podanych fragmentów, na którym opiera się wskazówka.",
    )
    text: str = Field(
        default="",
        description="Jedna wskazówka na żądanym poziomie, będąca zastosowaniem supporting_quote; bez gotowego rozwiązania i wyniku.",
    )
    source_ids: list[int] = Field(
        default_factory=list,
        description="Numery fragmentów materiałów (z listy w prompcie), na których oparto wskazówkę; puste tylko gdy materials_sufficient=false.",
    )


def _build_default_llm(model_name: str = DEFAULT_TUTOR_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Doradcy."""
    return ChatGroq(model=model_name, temperature=0.4)


def _format_materials(chunks: list[RetrievedChunk]) -> str:
    def clip(text: str) -> str:
        text = " ".join(text.split())
        return text if len(text) <= MAX_CHUNK_CHARS else text[:MAX_CHUNK_CHARS].rsplit(" ", 1)[0] + " …"

    return "\n".join(f"[{i}] ({c.source_file}, {c.slide_or_page}): {clip(c.text)}" for i, c in enumerate(chunks, start=1))


def _previous_hints(state: GraphState) -> list[str]:
    return [entry.hint for entry in state.get("session_history", []) if entry.hint]


def _course_id(state: GraphState, configurable: dict[str, Any]) -> str | None:
    return (str(state.get("course_id") or configurable.get("course_id") or "")).strip().lower() or None


# student nie widzi numeracji fragmentów
_PROMPT_INDEX_RE = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]")


def _clean_hint_text(text: str) -> str:
    return _PROMPT_INDEX_RE.sub("", normalize_math_delimiters(text)).strip()


def _failure(
    state: GraphState,
    new_acl: list[ACLMessage],
    error_msg: str,
    action: str,
    *,
    receiver: AgentName = AgentName.COORDINATOR,
    technical_reason: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Zapisuje błąd w stanie i FAILURE w acl_log (WF-10)."""
    content: dict[str, Any] = {"reason": error_msg, **extra}
    if technical_reason:
        content["technical_reason"] = technical_reason[:500]
    new_acl.append(
        acl(
            state,
            Performative.FAILURE,
            AgentName.TUTOR,
            receiver,
            action=action,
            protocol=Protocol.REQUEST,
            **content,
        )
    )
    return {"error": error_msg, "hint_draft": None, "acl_log": new_acl}


def _retrieve(
    state: GraphState,
    new_acl: list[ACLMessage],
    *,
    query: str,
    collection: Collection,
    course_id: str | None,
    min_similarity: float,
    exclude: set[str],
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """Pobiera materiały i loguje zapytanie w acl_log."""
    new_acl.append(
        acl(
            state,
            Performative.QUERY_REF,
            AgentName.TUTOR,
            AgentName.KNOWLEDGE_BASE,
            action="retrieve_materials",
            protocol=Protocol.QUERY,
            query=query[:300],
            course_id=course_id,
            excluded_chunks=len(exclude),
        )
    )
    chunks = retrieve_knowledge(
        query=query,
        requester=AgentName.TUTOR,
        top_k=top_k,
        doc_types=["material"],
        course_id=course_id,
        min_similarity=min_similarity,
        exclude_chunk_ids=exclude,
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
            sources=[f"{c.source_file} ({c.slide_or_page})" for c in chunks],
        )
    )
    return chunks


def _cached_chunks(state: GraphState) -> list[RetrievedChunk]:
    cached: list[RetrievedChunk] = []
    for raw in state.get("hint_chunks") or []:
        try:
            cached.append(raw if isinstance(raw, RetrievedChunk) else RetrievedChunk.model_validate(raw))
        except Exception:
            continue
    return cached


def tutor_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: szkic wskazówki dla Weryfikatora."""
    configurable = (config or {}).get("configurable", {})
    help_level: HelpLevel = state.get("help_level", 1)
    diagnosis = state.get("diagnosis")
    task_text = (state.get("task") or "").strip()
    review_notes = (state.get("review_notes") or "").strip() or None
    previous_draft = state.get("hint_draft")
    is_revision = bool(review_notes)

    new_acl: list[ACLMessage] = [
        acl(
            state,
            Performative.REQUEST,
            AgentName.COORDINATOR,
            AgentName.TUTOR,
            action="write_hint",
            protocol=Protocol.REQUEST,
            help_level=help_level,
            revision=is_revision,
        )
    ]

    try:
        if diagnosis is None:
            return _failure(state, new_acl, "TutorAgent error: brak diagnozy w stanie sesji.", "hint_failed")

        # poziom 3 tylko gdy zadanie jest w banku (ma wzorzec)
        if help_level == 3 and diagnosis.task_match == "none":
            return _failure(state, new_acl, _NO_REFERENCE_LEVEL3_MESSAGE, "hint_blocked_no_reference")

        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        collection: Collection = configurable.get("collection") or get_chroma_collection()
        course_id = _course_id(state, configurable)
        min_similarity = float(configurable.get("min_material_similarity", DEFAULT_MIN_MATERIAL_SIMILARITY))
        retry_backoff = float(configurable.get("llm_retry_backoff", 1.5))

        # przy poprawce używamy tych samych fragmentów, bez odrzuconych
        rejected = set(state.get("rejected_chunk_ids") or [])
        cached = _cached_chunks(state)
        if is_revision and cached:
            chunks = [c for c in cached if c.chunk_id not in rejected]
            if len(chunks) < len(cached):
                # szukamy innych źródeł
                query = " ".join(filter(None, [diagnosis.error_location, diagnosis.error_description, task_text]))
                exclude = rejected | {c.chunk_id for c in chunks}
                fresh = _retrieve(state, new_acl, query=query, collection=collection, course_id=course_id, min_similarity=min_similarity, exclude=exclude)
                if not fresh and not chunks:
                    return _failure(state, new_acl, _NO_NEW_MATERIALS_MESSAGE, "hint_failed_no_new_materials")
                chunks = (fresh + chunks)[:DEFAULT_TOP_K]
        else:
            query = " ".join(filter(None, [task_text, diagnosis.error_description or ""]))
            chunks = _retrieve(state, new_acl, query=query, collection=collection, course_id=course_id, min_similarity=min_similarity, exclude=rejected)
            if not chunks:
                return _failure(state, new_acl, _NO_MATERIALS_MESSAGE, "hint_failed_no_materials")

        revision_block = ""
        if review_notes:
            revision_block = (
                f"\n\nPoprzedni szkic został ODRZUCONY przez Weryfikatora.\n"
                f"Poprzedni szkic: {previous_draft.text if previous_draft else '(brak)'}\n"
                f"Uwagi Weryfikatora: {review_notes}\nPopraw szkic zgodnie z uwagami."
            )
        previous = _previous_hints(state)
        previous_block = "\n".join(f"- {h}" for h in previous) if previous else "(brak)"
        repeat_note = ""
        if state.get("hint_repeat_count", 0) > 0:
            repeat_note = "\nTo kolejna wskazówka na tym samym poziomie: zmień ujęcie albo zajmij się innym podpunktem, z którym student ma problem.\n"
        human_prompt = (
            f"{_LEVEL_INSTRUCTIONS[help_level]}\n{repeat_note}\n"
            f"Treść zadania:\n{task_text or '(zawarta w próbie)'}\n\n"
            f"Próba studenta:\n{state.get('attempt') or '(brak)'}\n\n"
            f"Diagnoza: miejsce błędu: {diagnosis.error_location or '(nie wskazano)'}; "
            f"opis: {diagnosis.error_description or '(brak)'}; status próby: {diagnosis.attempt_status}\n\n"
            f"Dotychczasowe wskazówki dla studenta (NIE powtarzaj ich treści):\n{previous_block}\n\n"
            f"Materiały wykładowe:\n{_format_materials(chunks)}"
            f"{revision_block}"
        )
        try:
            draft_out: _HintLLMOutput = invoke_structured(
                llm,
                _HintLLMOutput,
                [SystemMessage(content=_TUTOR_SYSTEM_PROMPT), HumanMessage(content=human_prompt)],
                backoff_seconds=retry_backoff,
            )
        except Exception as exc:
            logger.exception("TutorAgent: wywołanie LLM nieudane")
            return _failure(state, new_acl, user_facing_error(exc, "przygotowywania wskazówki"), "hint_failed", technical_reason=f"TutorAgent error: {exc}")

        if not draft_out.materials_sufficient:
            concepts = [c.strip() for c in draft_out.missing_concepts if c.strip()]
            message = _INSUFFICIENT_MATERIALS_MESSAGE.format(concepts=f" ({', '.join(concepts)})" if concepts else "")
            return _failure(state, new_acl, message, "hint_failed_insufficient_materials", missing_concepts=concepts)

        # cytaty z metadanych pobranych fragmentów, nie z tekstu LLM
        valid_ids = sorted({i for i in draft_out.source_ids if 1 <= i <= len(chunks)})
        if not valid_ids:
            return _failure(state, new_acl, "TutorAgent error: model nie wskazał żadnego istniejącego źródła.", "hint_failed")
        text = _clean_hint_text(draft_out.text)
        if not text:
            return _failure(state, new_acl, "TutorAgent error: model zwrócił pustą wskazówkę.", "hint_failed")
        citations: list[Citation] = []
        for i in valid_ids:
            citation = chunks[i - 1].to_citation()
            if citation not in citations:
                citations.append(citation)

        hint_draft = HintDraft(
            level=help_level,
            text=text,
            citations=citations,
            supporting_quote=" ".join(draft_out.supporting_quote.split()) or None,
        )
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
        return {
            "hint_draft": hint_draft,
            "hint_chunks": [c.model_dump(mode="json") for c in chunks],
            "error": None,
            "acl_log": new_acl,
        }

    except Exception as exc:
        logger.exception("TutorAgent: nieoczekiwany błąd")
        return _failure(state, new_acl, user_facing_error(exc, "przygotowywania wskazówki"), "hint_failed", technical_reason=f"TutorAgent error: {exc}")


def forward_hint(state: GraphState) -> dict[str, Any]:
    """Przekazuje zatwierdzoną wskazówkę Koordynatorowi."""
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


_GENERIC_CONCEPT_WORDS = {"kryterium", "metoda", "metody", "pojęcie", "zasada", "reguła", "wzór", "definicja", "oraz", "dla", "się"}


def _concept_in_context(concept: str, context_words: set[str]) -> bool:
    """Czy pojęcie występuje w zadaniu, próbie lub wskazówkach."""
    words = [w for w in content_words(concept, min_len=3) if w not in _GENERIC_CONCEPT_WORDS]
    if not words:
        words = content_words(concept, min_len=3)
    if not words:
        return False
    return all(any(cw.startswith(w[:5]) for cw in context_words) for w in words)


def _filter_key_concepts(concepts: list[str], context: str, limit: int = 5) -> list[str]:
    context_words = set(content_words(context, min_len=3))
    kept: list[str] = []
    for concept in concepts:
        cleaned = normalize_math_delimiters(concept.strip())
        if cleaned and cleaned not in kept and _concept_in_context(cleaned, context_words):
            kept.append(cleaned)
    return kept[:limit]


def summary_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: podsumowanie sesji po rozwiązaniu zadania."""
    configurable = (config or {}).get("configurable", {})
    task_text = (state.get("task") or "").strip()
    attempt = state.get("attempt") or ""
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
        min_similarity = float(configurable.get("min_material_similarity", DEFAULT_MIN_MATERIAL_SIMILARITY))

        chunks = _retrieve(
            state,
            new_acl,
            query=task_text or attempt,
            collection=collection,
            course_id=_course_id(state, configurable),
            min_similarity=min_similarity,
            exclude=set(),
        )
        steps = "\n".join(
            f"{n}. status={e.attempt_status}, poziom pomocy={e.help_level}, wskazówka={e.hint or '(brak)'}" for n, e in enumerate(history, start=1)
        )
        human_prompt = (
            f"Treść zadania:\n{task_text or '(brak)'}\n\n"
            f"Przebieg sesji:\n{steps or '(student rozwiązał zadanie bez wskazówek)'}\n\n"
            f"Ostatnia (poprawna) próba studenta:\n{attempt or '(brak)'}\n\n"
            f"Materiały wykładowe:\n{_format_materials(chunks) if chunks else '(brak)'}"
        )
        try:
            summary: SessionSummary = invoke_structured(
                llm,
                SessionSummary,
                [SystemMessage(content=_SUMMARY_SYSTEM_PROMPT), HumanMessage(content=human_prompt)],
                backoff_seconds=float(configurable.get("llm_retry_backoff", 1.5)),
            )
        except Exception as exc:
            logger.exception("TutorAgent: podsumowanie nieudane")
            result = _failure(
                state,
                new_acl,
                user_facing_error(exc, "przygotowywania podsumowania"),
                "summary_failed",
                technical_reason=f"TutorAgent error (podsumowanie): {exc}",
            )
            result.pop("hint_draft")
            return result

        concept_context = "\n".join([task_text, attempt, *(e.hint or "" for e in history)])
        summary = SessionSummary(
            summary=normalize_math_delimiters(summary.summary).strip(),
            key_concepts=_filter_key_concepts(summary.key_concepts, concept_context),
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
        logger.exception("TutorAgent: nieoczekiwany błąd podsumowania")
        result = _failure(
            state, new_acl, user_facing_error(exc, "przygotowywania podsumowania"), "summary_failed", technical_reason=f"TutorAgent error (podsumowanie): {exc}"
        )
        result.pop("hint_draft")
        return result
