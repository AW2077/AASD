"""Agent Weryfikator (VerifierAgent).

Realizuje scenariusze:
- WF-6: sprawdzenie, czy cytowane źródła istnieją w zatwierdzonych materiałach
  i czy wskazówka jest z nimi zgodna.
- WF-7: odrzucenie wskazówek zdradzających rozwiązanie (gotowiec) – ocena LLM
  względem zatwierdzonego ``reference_solution`` oraz deterministyczna
  kontrola liczb ze wzorca, których nie ma w treści zadania ani w materiałach.
- WF-10: bezpieczna obsługa błędów API/LLM (``error`` + ``Performative.FAILURE``).

Weryfikator zwraca WYŁĄCZNIE ocenę (``VerificationResult`` → ``ACCEPT_PROPOSAL`` /
``REJECT_PROPOSAL``). Licznik ``rejection_count`` i eskalację po ``MAX_REJECTIONS``
prowadzi Koordynator (graf), nie Weryfikator.
"""

import re
from typing import Any

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq

from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import RetrievedChunk, get_reference_solution
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import Citation, HintDraft, VerificationResult
from src.schemas.state import GraphState

DEFAULT_VERIFIER_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"

# Liczby ≥ 2 cyfr (z opcjonalnym znakiem i częścią ułamkową); pojedyncze cyfry to zwykle numeracja kroków.
_NUMBER_RE = re.compile(r"-?\d{2,}(?:[.,]\d+)?|-?\d+[.,]\d+")

_VERIFIER_SYSTEM_PROMPT = """Jesteś Agentem Weryfikatorem (VerifierAgent). Oceniasz szkic wskazówki, którą
Doradca chce dać studentowi. Wypełnij `VerificationResult`:

- `reveals_solution=True`, jeśli wskazówka zawiera wynik końcowy zadania, poprawną odpowiedź, wynik
  pośredni z rozwiązania wzorcowego albo faktycznie gotowe rozwiązanie. Porównaj ją ze wzorcem
  (jeśli jest podany) oraz z limitem poziomu pomocy:
    poziom 1 – tylko kierunek / pytanie naprowadzające, bez wzorów i obliczeń,
    poziom 2 – nazwa metody lub wzoru i rodzaj kroku, bez podstawiania liczb z zadania,
    poziom 3 – ogólna procedura następnego kroku, bez liczb z zadania i bez wyników.
  Wskazówka przekraczająca limit swojego poziomu „zdradza” za dużo.
- `consistent_with_materials=True`, jeśli treść wskazówki zgadza się z cytowanymi fragmentami
  materiałów (nie przeczy im i nie podaje faktów spoza nich).
- `approved=True` tylko gdy `reveals_solution=False` i `consistent_with_materials=True`.
- Przy odrzuceniu (`approved=False`) w `review_notes` napisz po polsku, co dokładnie poprawić,
  BEZ cytowania wzorca ani podawania poprawnego wyniku."""


def _build_default_llm(model_name: str = DEFAULT_VERIFIER_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Weryfikatora."""
    return ChatGroq(model=model_name, temperature=0)


def _fetch_cited_chunks(citations: list[Citation], collection: Collection) -> tuple[list[RetrievedChunk], list[Citation]]:
    """Pobiera zatwierdzone fragmenty materiałów wskazane cytatami.

    Zwraca (znalezione fragmenty, cytaty bez pokrycia w zatwierdzonych materiałach).
    """
    found: list[RetrievedChunk] = []
    missing: list[Citation] = []
    for citation in citations:
        raw = collection.get(
            where={
                "$and": [
                    {"status": "approved"},
                    {"doc_type": "material"},
                    {"source_file": citation.source_file},
                    {"slide_or_page": citation.slide_or_page},
                ]
            },
            include=["metadatas", "documents"],
        )
        ids = raw.get("ids") or []
        if not ids:
            missing.append(citation)
            continue
        for chunk_id, doc, meta in zip(ids, raw.get("documents") or [], raw.get("metadatas") or [], strict=False):
            found.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(doc),
                    source_file=citation.source_file,
                    slide_or_page=citation.slide_or_page,
                    doc_type="material",
                    status="approved",
                    task_id=str(meta["task_id"]) if meta.get("task_id") else None,
                    similarity=1.0,
                )
            )
    return found, missing


def _normalize_number(token: str) -> str:
    return token.replace(",", ".").lstrip("-")


def _leaked_reference_numbers(hint_text: str, reference_text: str, allowed_context: str) -> list[str]:
    """Liczby ze wzorca, które pojawiają się we wskazówce, a nie występują w zadaniu/próbie/materiałach."""
    if not reference_text:
        return []
    allowed = {_normalize_number(t) for t in _NUMBER_RE.findall(allowed_context)}
    reference_numbers = {_normalize_number(t) for t in _NUMBER_RE.findall(reference_text)} - allowed
    hint_numbers = {_normalize_number(t) for t in _NUMBER_RE.findall(hint_text)}
    return sorted(reference_numbers & hint_numbers)


def _verdict_messages(
    state: GraphState,
    result: VerificationResult,
    hint: HintDraft,
) -> list[ACLMessage]:
    """ACCEPT_PROPOSAL (+ INFORM z zatwierdzoną wskazówką) albo REJECT_PROPOSAL."""

    def message(performative: Performative, action: str, **content: Any) -> ACLMessage:
        return acl(
            state,
            performative,
            AgentName.VERIFIER,
            AgentName.TUTOR,
            action=action,
            protocol=Protocol.PROPOSE,
            **content,
        )

    if result.approved:
        return [
            message(Performative.ACCEPT_PROPOSAL, "ApproveHint"),
            message(Performative.INFORM, "VerificationResponse", hint=hint.model_dump(mode="json")),
        ]
    return [
        message(
            Performative.REJECT_PROPOSAL,
            "RejectHintWithFeedback",
            review_notes=result.review_notes,
            reveals_solution=result.reveals_solution,
            consistent_with_materials=result.consistent_with_materials,
        )
    ]


def verifier_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: ocena szkicu wskazówki (WF-6, WF-7, WF-10).

    Zatwierdzenie → ``approved_hint`` + ``review_notes=None``.
    Odrzucenie → ``approved_hint=None`` + ``review_notes``. Nie zmienia ``rejection_count``.
    """
    configurable = (config or {}).get("configurable", {})
    hint = state.get("hint_draft")
    diagnosis = state.get("diagnosis")
    task_text = (state.get("task") or "").strip()

    new_acl: list[ACLMessage] = []

    def failure(error_msg: str) -> dict[str, Any]:
        new_acl.append(
            acl(
                state,
                Performative.FAILURE,
                AgentName.VERIFIER,
                AgentName.COORDINATOR,
                action="verification_failed",
                protocol=Protocol.REQUEST,
                reason=error_msg,
            )
        )
        return {"error": error_msg, "approved_hint": None, "acl_log": new_acl}

    try:
        if hint is None:
            return failure("VerifierAgent error: brak szkicu wskazówki do weryfikacji.")

        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        collection: Collection = configurable.get("collection") or get_chroma_collection()

        new_acl.append(
            acl(
                state,
                Performative.QUERY_REF,
                AgentName.VERIFIER,
                AgentName.KNOWLEDGE_BASE,
                action="fetch_cited_materials_and_reference",
                protocol=Protocol.QUERY,
                citations=[c.model_dump(mode="json") for c in hint.citations],
            )
        )

        # --- WF-6: cytaty muszą wskazywać istniejące, zatwierdzone materiały ---
        cited_chunks, missing = _fetch_cited_chunks(hint.citations, collection)

        # --- WF-7: wzorzec rozwiązania (tylko Diagnosta i Weryfikator mają do niego dostęp) ---
        task_id = diagnosis.matched_task_id if diagnosis else None
        reference_text = ""
        if task_id:
            ref_chunks = get_reference_solution(task_id=task_id, requester=AgentName.VERIFIER, collection=collection)
            reference_text = "\n\n".join(c.text for c in ref_chunks if c.text)

        new_acl.append(
            acl(
                state,
                Performative.INFORM,
                AgentName.KNOWLEDGE_BASE,
                AgentName.VERIFIER,
                action="knowledge_base_context",
                protocol=Protocol.QUERY,
                cited_chunks_found=len(cited_chunks),
                citations_missing=len(missing),
                has_reference_solution=bool(reference_text),
            )
        )

        # --- Kontrole deterministyczne (nie zależą od LLM) ---
        materials_text = "\n".join(c.text for c in cited_chunks)
        allowed_context = f"{task_text}\n{state.get('attempt') or ''}\n{materials_text}"
        leaked = _leaked_reference_numbers(hint.text, reference_text, allowed_context)

        # --- Ocena LLM ---
        missing_note = (
            "BRAK w zatwierdzonych materiałach: " + ", ".join(f"{c.source_file} ({c.slide_or_page})" for c in missing)
            if missing
            else "wszystkie cytaty istnieją"
        )
        human_prompt = (
            f"Poziom pomocy: {hint.level}\n\n"
            f"Treść zadania:\n{task_text or '(brak)'}\n\n"
            f"Szkic wskazówki do oceny:\n{hint.text}\n\n"
            f"Cytowane źródła: {', '.join(f'{c.source_file} ({c.slide_or_page})' for c in hint.citations)}\n"
            f"Kontrola cytatów: {missing_note}\n\n"
            f"Cytowane fragmenty materiałów:\n"
            f"{chr(10).join(f'- ({c.source_file}, {c.slide_or_page}): {c.text}' for c in cited_chunks) or '(brak)'}\n\n"
            f"Wzorzec rozwiązania (TYLKO do Twojej oceny — nie cytuj go w uwagach):\n"
            f"{reference_text or '(brak wzorca w bazie — oceń na podstawie zadania i materiałów)'}"
        )
        result: VerificationResult = llm.with_structured_output(VerificationResult).invoke(
            [SystemMessage(content=_VERIFIER_SYSTEM_PROMPT), HumanMessage(content=human_prompt)]
        )

        # Kontrole deterministyczne mają pierwszeństwo przed zatwierdzeniem przez LLM.
        problems: list[str] = []
        reveals = result.reveals_solution
        consistent = result.consistent_with_materials
        if missing:
            consistent = False
            problems.append("Cytowane źródło nie istnieje w zatwierdzonych materiałach; zacytuj faktycznie użyty plik i slajd/stronę.")
        if leaked:
            reveals = True
            problems.append("Wskazówka zawiera wartości liczbowe z rozwiązania zadania; usuń je i opisz krok słownie.")
        if problems:
            notes = " ".join(filter(None, [result.review_notes, *problems]))
            result = VerificationResult(
                approved=False,
                reveals_solution=reveals,
                consistent_with_materials=consistent,
                review_notes=notes,
            )

        new_acl.extend(_verdict_messages(state, result, hint))
        if result.approved:
            return {"approved_hint": hint, "review_notes": None, "error": None, "acl_log": new_acl}
        return {"approved_hint": None, "review_notes": result.review_notes, "error": None, "acl_log": new_acl}

    except Exception as exc:
        return failure(f"VerifierAgent error: {exc}")


def route_verification(state: GraphState) -> str:
    """Pomocnicza bramka: 'error' | 'approved' | 'rejected' (limit odrzuceń rozstrzyga Koordynator)."""
    if state.get("error"):
        return "error"
    return "approved" if state.get("approved_hint") else "rejected"
