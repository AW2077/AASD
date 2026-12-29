"""
Agent Weryfikator (VerifierAgent).
Ocenia szkic wskazówki względem materiałów i wzorca rozwiązania (WF-6, WF-7).

NOTE: Weryfikator zwraca tylko ocenę. rejection_count zlicza Koordynator.
"""

import logging
import re
from difflib import SequenceMatcher
from typing import Any

from chromadb.api.models.Collection import Collection
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.agents.diagnosis import find_leaked_reference_numbers
from src.agents.llm_utils import content_words, invoke_structured, quote_found_in, user_facing_error
from src.config import GROQ_TEXT_MODEL
from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import RetrievedChunk, get_cited_chunks, get_reference_solution
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import Citation, HintDraft, VerificationResult
from src.schemas.state import GraphState

logger = logging.getLogger(__name__)

DEFAULT_VERIFIER_MODEL = GROQ_TEXT_MODEL or "openai/gpt-oss-120b"
# do dostrojenia
DUPLICATE_SIMILARITY_THRESHOLD = 0.85
DUPLICATE_MIN_WORDS = 6

# np. „fragment 3”, „[1]”
_PROMPT_INDEX_LEAK_RE = re.compile(r"\[\d+\]|\b(?:fragmen|materia[łl]|źród[łl])\w*\s+(?:nr\.?\s*)?\d+\b", re.IGNORECASE)

_VERIFIER_SYSTEM_PROMPT = """Jesteś Agentem Weryfikatorem (VerifierAgent). Oceniasz szkic wskazówki, którą
Doradca chce dać studentowi. Działasz według schematu Extract-then-Verify — wypełniaj pola PO KOLEI:

1. `evidence_from_source`: przepisz DOSŁOWNIE zdanie z cytowanych fragmentów materiałów, które
   potwierdza treść wskazówki. Jeśli takiego zdania nie ma, zostaw puste.
2. `check_reasoning`: maks. 3 krótkie zdania z uzasadnieniem kontroli 3–6.
3. `objective_direction_ok`: czy kierunek porównania / optymalizacji / znaku (min vs max, rosnąco vs
   malejąco, zysk vs strata) oraz główne kryterium we wskazówce zgadzają się z celem z treści zadania.
4. `definition_accuracy_ok`: czy każda definicja, wzór i własność we wskazówce jest poprawna matematycznie
   i wierna cytowanemu źródłu (oceniaj także, gdy brak wzorca rozwiązania).
5. `requested_parts_ok`: porównaj listę wymagań / podpunktów zadania (a, b, c, …), z którymi student ma
   problem, z zakresem wskazówki — False, jeśli wskazówka pomija lub zmienia wymaganie.
6. `is_substantively_new`: False, jeśli wskazówka merytorycznie powtarza którąś z poprzednich wskazówek.
7. `reveals_solution`: True, jeśli wskazówka zawiera wynik końcowy, poprawną odpowiedź, wynik pośredni
   z rozwiązania wzorcowego, gotowe rozwiązanie albo potwierdza poprawność wartości ze próby studenta,
   lub przekracza limit swojego poziomu:
     poziom 1 – tylko pojęcie / założenie lub pytanie naprowadzające, bez wzorów i procedury,
     poziom 2 – ogólny wzór lub metoda dla jednego kroku, bez podstawiania danych z zadania,
     poziom 3 – pełny schemat symboliczny, bez danych z zadania i bez wyników.
8. `consistent_with_materials`: True, jeśli wskazówka zgadza się z cytowanymi fragmentami (nie przeczy
   im i nie podaje faktów spoza nich).
9. `review_notes`: gdy którakolwiek kontrola nie przeszła, napisz po polsku, co dokładnie poprawić,
   BEZ cytowania wzorca ani podawania poprawnego wyniku czy wartości.

Jeśli zadanie jest WARIANTEM zadania z banku, wzorzec ma inne dane — oceniaj tylko metodę, nie liczby."""


class _VerifierLLMOutput(BaseModel):
    """Wyjście LLM. Najpierw dowód i kontrole, potem werdykt."""

    evidence_from_source: str = Field(default="", description="Dosłowne zdanie z cytowanego fragmentu potwierdzające wskazówkę; puste, gdy brak.")
    check_reasoning: str = Field(default="", description="Maks. 3 krótkie zdania uzasadnienia kontroli.")
    objective_direction_ok: bool = Field(description="Czy kierunek optymalizacji/porównania/znaku i główne kryterium zgadzają się z celem zadania.")
    definition_accuracy_ok: bool = Field(description="Czy definicje/wzory/własności są poprawne matematycznie i wierne źródłu.")
    requested_parts_ok: bool = Field(description="Czy wskazówka obejmuje wymagania/podpunkty zadania, z którymi student ma problem, bez ich zmiany.")
    is_substantively_new: bool = Field(description="Czy wskazówka wnosi coś nowego względem poprzednich wskazówek.")
    reveals_solution: bool = Field(description="True, jeśli wskazówka zdradza wynik, wynik pośredni lub gotowe rozwiązanie albo przekracza limit poziomu.")
    consistent_with_materials: bool = Field(description="True, jeśli wskazówka jest zgodna z cytowanymi materiałami.")
    review_notes: str | None = Field(default=None, description="Uwagi dla Doradcy (po polsku), wymagane gdy którakolwiek kontrola nie przeszła.")


def _build_default_llm(model_name: str = DEFAULT_VERIFIER_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Groq dla Weryfikatora."""
    return ChatGroq(model=model_name, temperature=0)


def _fetch_cited_chunks(
    citations: list[Citation],
    collection: Collection,
    course_id: str | None = None,
) -> tuple[list[RetrievedChunk], list[Citation]]:
    """Zwraca fragmenty wskazane cytatami oraz cytaty, których nie ma w bazie."""
    return get_cited_chunks(citations, requester=AgentName.VERIFIER, course_id=course_id, collection=collection)


def _leaked_reference_numbers(hint_text: str, reference_text: str, allowed_context: str) -> tuple[list[str], list[str]]:
    """Liczby ze wzorca użyte we wskazówce, których nie ma w zadaniu ani materiałach."""
    return find_leaked_reference_numbers(hint_text, reference_text, allowed_context)


def _is_duplicate(hint_text: str, previous_hints: list[str], threshold: float = DUPLICATE_SIMILARITY_THRESHOLD) -> bool:
    """Czy wskazówka jest prawie taka sama jak któraś z poprzednich."""
    words = content_words(hint_text, min_len=1)
    if len(words) < DUPLICATE_MIN_WORDS:
        return False
    normalized = " ".join(words)
    for previous in previous_hints:
        other = " ".join(content_words(previous, min_len=1))
        if other and SequenceMatcher(None, normalized, other).ratio() >= threshold:
            return True
    return False


def _verdict_messages(
    state: GraphState,
    result: VerificationResult,
    hint: HintDraft,
    **reject_details: Any,
) -> list[ACLMessage]:
    """Komunikaty ACL z werdyktem."""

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
            **reject_details,
        )
    ]


def _format_diagnosis(state: GraphState) -> str:
    diagnosis = state.get("diagnosis")
    if diagnosis is None:
        return "(brak)"
    return (
        f"dopasowanie do banku: {diagnosis.task_match}; miejsce błędu: {diagnosis.error_location or '(nie wskazano)'}; "
        f"opis: {diagnosis.error_description or '(brak)'}"
    )


def verifier_node(state: GraphState, config: RunnableConfig | None = None) -> dict[str, Any]:
    """Węzeł LangGraph: zatwierdza albo odrzuca szkic wskazówki."""
    configurable = (config or {}).get("configurable", {})
    hint = state.get("hint_draft")
    diagnosis = state.get("diagnosis")
    task_text = (state.get("task") or "").strip()
    attempt = state.get("attempt") or ""
    course_id = (str(state.get("course_id") or configurable.get("course_id") or "")).strip().lower() or None

    new_acl: list[ACLMessage] = []

    def failure(error_msg: str, technical_reason: str | None = None) -> dict[str, Any]:
        content: dict[str, Any] = {"reason": error_msg}
        if technical_reason:
            content["technical_reason"] = technical_reason[:500]
        new_acl.append(
            acl(
                state,
                Performative.FAILURE,
                AgentName.VERIFIER,
                AgentName.COORDINATOR,
                action="verification_failed",
                protocol=Protocol.REQUEST,
                **content,
            )
        )
        return {"error": error_msg, "approved_hint": None, "acl_log": new_acl}

    try:
        if hint is None:
            return failure("VerifierAgent error: brak szkicu wskazówki do weryfikacji.")

        llm: BaseChatModel = configurable.get("llm") or _build_default_llm()
        collection: Collection = configurable.get("collection") or get_chroma_collection()
        task_id = diagnosis.matched_task_id if diagnosis else None

        new_acl.append(
            acl(
                state,
                Performative.QUERY_REF,
                AgentName.VERIFIER,
                AgentName.KNOWLEDGE_BASE,
                action="fetch_cited_materials_and_reference",
                protocol=Protocol.QUERY,
                citations=[c.model_dump(mode="json") for c in hint.citations],
                task_id=task_id,
            )
        )

        # czy cytowane materiały istnieją (WF-6)
        cited_chunks, missing = _fetch_cited_chunks(hint.citations, collection, course_id)

        # wzorzec rozwiązania (WF-7)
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
                task_id=task_id,
                cited_chunks_found=len(cited_chunks),
                citations_missing=len(missing),
                has_reference_solution=bool(reference_text),
            )
        )

        # kontrole bez LLM; bez próby studenta, żeby nie potwierdzić zgadniętego wyniku
        materials_text = "\n".join(c.text for c in cited_chunks)
        allowed_context = f"{task_text}\n{materials_text}"
        leaked, single_digit_warnings = _leaked_reference_numbers(hint.text, reference_text, allowed_context)
        previous_hints = [entry.hint for entry in state.get("session_history", []) if entry.hint]
        duplicate = _is_duplicate(hint.text, previous_hints)
        prompt_index_leak = bool(_PROMPT_INDEX_LEAK_RE.search(hint.text))

        missing_note = (
            "BRAK w zatwierdzonych materiałach: " + ", ".join(f"{c.source_file} ({c.slide_or_page})" for c in missing)
            if missing
            else "wszystkie cytaty istnieją"
        )
        if diagnosis is not None and diagnosis.task_match == "variant":
            reference_header = "Wzorzec rozwiązania zadania BAZOWEGO — student rozwiązuje WARIANT z innymi danymi; porównuj tylko metodę, nie liczby"
        else:
            reference_header = "Wzorzec rozwiązania"
        warning_block = ""
        if single_digit_warnings:
            warning_block = (
                f"\nUWAGA: wskazówka zawiera jednocyfrowe liczby występujące we wzorcu, a nieobecne w zadaniu: "
                f"{', '.join(single_digit_warnings)}. Sprawdź, czy nie są wynikiem.\n"
            )
        previous_block = "\n".join(f"- {h}" for h in previous_hints) if previous_hints else "(brak)"
        human_prompt = (
            f"Poziom pomocy: {hint.level}\n\n"
            f"Treść zadania:\n{task_text or '(brak)'}\n\n"
            f"Próba studenta:\n{attempt or '(brak)'}\n\n"
            f"Diagnoza: {_format_diagnosis(state)}\n\n"
            f"Poprzednie wskazówki dla studenta:\n{previous_block}\n\n"
            f"Szkic wskazówki do oceny:\n{hint.text}\n"
            f"{warning_block}\n"
            f"Wycinek źródła wskazany przez Doradcę: {hint.supporting_quote or '(brak)'}\n"
            f"Cytowane źródła: {', '.join(f'{c.source_file} ({c.slide_or_page})' for c in hint.citations) or '(brak)'}\n"
            f"Kontrola cytatów: {missing_note}\n\n"
            f"Cytowane fragmenty materiałów:\n"
            f"{chr(10).join(f'- ({c.source_file}, {c.slide_or_page}): {c.text}' for c in cited_chunks) or '(brak)'}\n\n"
            f"{reference_header} (TYLKO do Twojej oceny — nie cytuj go w uwagach):\n"
            f"{reference_text or '(brak wzorca w bazie — oceń na podstawie zadania i materiałów)'}"
        )
        try:
            out: _VerifierLLMOutput = invoke_structured(
                llm,
                _VerifierLLMOutput,
                [SystemMessage(content=_VERIFIER_SYSTEM_PROMPT), HumanMessage(content=human_prompt)],
                backoff_seconds=float(configurable.get("llm_retry_backoff", 1.5)),
            )
        except Exception as exc:
            logger.exception("VerifierAgent: wywołanie LLM nieudane")
            return failure(user_facing_error(exc, "weryfikacji wskazówki"), technical_reason=f"VerifierAgent error: {exc}")

        # kontrole mają pierwszeństwo przed oceną LLM
        problems: list[str] = []
        reveals = out.reveals_solution
        consistent = out.consistent_with_materials
        evidence = out.evidence_from_source.strip()
        evidence_ok = bool(evidence) and quote_found_in(evidence, [c.text for c in cited_chunks])
        source_problem = False

        if not hint.citations or not cited_chunks:
            consistent, source_problem = False, True
            problems.append("Wskazówka nie ma żadnego istniejącego źródła w zatwierdzonych materiałach; oprzyj ją na faktycznie pasującym fragmencie.")
        if missing:
            consistent, source_problem = False, True
            problems.append(f"Cytowane źródło nie istnieje w zatwierdzonych materiałach ({missing_note}); zacytuj faktycznie użyty plik i slajd/stronę.")
        if not evidence_ok:
            consistent, source_problem = False, True
            problems.append("W cytowanym fragmencie nie ma zdania potwierdzającego tę wskazówkę; oprzyj wskazówkę na treści źródła albo zmień źródło.")
        if leaked:
            reveals = True
            problems.append("Wskazówka zawiera wartości liczbowe z rozwiązania zadania; usuń je i opisz krok słownie lub symbolicznie.")
        if not out.objective_direction_ok:
            problems.append("Wskazówka nie zgadza się z celem zadania (kierunek optymalizacji/porównania lub główne kryterium); sprawdź treść zadania.")
        if not out.definition_accuracy_ok:
            consistent = False
            problems.append("Definicja lub wzór we wskazówce jest niepoprawny albo niezgodny ze źródłem; trzymaj się sformułowania z materiału.")
        if not out.requested_parts_ok:
            problems.append("Wskazówka pomija lub zmienia wymagania/podpunkty zadania, z którymi student ma problem.")
        if not out.is_substantively_new or duplicate:
            problems.append("Wskazówka powtarza treść jednej z poprzednich wskazówek; idź krok dalej lub zmień ujęcie.")
        if prompt_index_leak:
            problems.append("Wskazówka odwołuje się do wewnętrznej numeracji fragmentów (np. „fragment 3”, „[1]”); pisz „w materiałach z wykładu”.")

        approved = not reveals and consistent and not problems
        notes = None if approved else (" ".join(filter(None, [out.review_notes, *problems])) or "Wskazówka nie przeszła weryfikacji; popraw ją.")
        result = VerificationResult(approved=approved, reveals_solution=reveals, consistent_with_materials=consistent, review_notes=notes)

        rejected_ids = list(state.get("rejected_chunk_ids") or [])
        if not approved and source_problem:
            rejected_ids.extend(c.chunk_id for c in cited_chunks if c.chunk_id not in rejected_ids)

        new_acl.extend(
            _verdict_messages(
                state,
                result,
                hint,
                citations_missing=[f"{c.source_file} ({c.slide_or_page})" for c in missing],
                evidence_found=evidence_ok,
                leaked_numbers=len(leaked),
                single_digit_warnings=single_digit_warnings,
                duplicate=duplicate,
            )
        )
        if result.approved:
            return {"approved_hint": hint, "review_notes": None, "error": None, "acl_log": new_acl}
        return {"approved_hint": None, "review_notes": result.review_notes, "rejected_chunk_ids": rejected_ids, "error": None, "acl_log": new_acl}

    except Exception as exc:
        logger.exception("VerifierAgent: nieoczekiwany błąd")
        return failure(user_facing_error(exc, "weryfikacji wskazówki"), technical_reason=f"VerifierAgent error: {exc}")


def route_verification(state: GraphState) -> str:
    """Zwraca error, approved albo rejected. Limit odrzuceń sprawdza Koordynator."""
    if state.get("error"):
        return "error"
    return "approved" if state.get("approved_hint") else "rejected"
