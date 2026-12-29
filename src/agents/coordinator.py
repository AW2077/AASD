"""Agent Koordynator sesji (SessionCoordinatorAgent).

Steruje przebiegiem jednej tury sesji według stałych reguł (bez LLM):
- WF-3: kieruje niejasną próbę do osobnego węzła `clarify_node`,
- WF-5: ustala poziom pomocy; poziom rośnie tylko na prośbę studenta o dalszą pomoc,
- WF-7: zlicza odrzucenia Weryfikatora i przerywa pętlę po `MAX_REJECTIONS`,
- WF-8: dopisuje dostarczone wskazówki i rozwiązanie do historii sesji,
- WF-9: przekazuje studentowi podsumowanie po rozwiązaniu zadania,
- WF-10: przekazuje studentowi komunikaty o błędach i wyczerpaniu limitów.
"""

from typing import Any

from src.config import MAX_HINT_REPEATS, MAX_REJECTIONS
from src.schemas.fipa_acl import AgentName, Performative, Protocol, acl
from src.schemas.outputs import HelpLevel
from src.schemas.state import GraphState, HistoryEntry

FIRST_HELP_LEVEL: HelpLevel = 1
MAX_HELP_LEVEL: HelpLevel = 3
MAX_HELP_LEVEL_WITHOUT_REFERENCE: HelpLevel = 2

_HINT_LIMIT_MESSAGE = "Wykorzystano limit wskazówek dla tego problemu. Spróbuj wykonać kolejny krok i prześlij nową próbę rozwiązania."
_HINT_LIMIT_NO_REFERENCE_MESSAGE = (
    "Wykorzystano limit wskazówek dla tego problemu. Zadanie nie ma zatwierdzonego wzorca rozwiązania, "
    "więc wskazówki na poziomie 3 są niedostępne. Prześlij nową próbę albo zgłoś zadanie prowadzącemu."
)
_REJECTION_LIMIT_MESSAGE = "Nie udało się przygotować bezpiecznej wskazówki (limit odrzuceń). Spróbuj ponownie lub prześlij nową próbę."


def _is_repeated_attempt(state: GraphState) -> bool:
    """Sprawdza, czy bieżąca próba jest ostatnią próbą zapisaną w historii."""
    last_attempt = next((entry.attempt for entry in reversed(state.get("session_history", [])) if entry.attempt), None)
    return last_attempt is not None and state.get("attempt") == last_attempt


def route_request(state: GraphState) -> str:
    """Zwraca error, next_hint albo attempt.

    Prośba o dalszą pomoc pomija Diagnostę tylko wtedy, gdy bieżąca próba została już zdiagnozowana.
    """
    if state.get("error"):
        return "error"
    if state.get("next_hint_request") and state.get("diagnosis") and _is_repeated_attempt(state):
        return "next_hint"
    return "attempt"


def route_diagnosis(state: GraphState) -> str:
    """Zwraca error, clarify, solved albo hint."""
    if state.get("error"):
        return "error"
    diagnosis = state.get("diagnosis")
    needs_clarification = bool(diagnosis.get("needs_clarification") if isinstance(diagnosis, dict) else getattr(diagnosis, "needs_clarification", False))
    already_clarified = bool((state.get("clarification") or "").strip())
    if state.get("attempt_status") == "unclear" and needs_clarification and not already_clarified:
        return "clarify"
    return "solved" if state.get("attempt_status") == "solved" else "hint"


def route_result(state: GraphState) -> str:
    """Zwraca error albo ok dla węzłów, które mogą zakończyć turę błędem."""
    return "error" if state.get("error") else "ok"


def plan_hint(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: ustala poziom pomocy i czyści dane wskazówki z poprzedniej tury."""
    max_level = MAX_HELP_LEVEL if state.get("has_reference") else MAX_HELP_LEVEL_WITHOUT_REFERENCE
    help_level = state.get("help_level")
    repeat_count = state.get("hint_repeat_count", 0)
    next_hint_request = bool(state.get("next_hint_request"))
    # approved_hint z poprzedniej tury oznacza, że wskazówka na tym poziomie dotarła do studenta
    previous_hint_delivered = state.get("approved_hint") is not None

    is_new_attempt = not (next_hint_request and _is_repeated_attempt(state))
    if help_level is None or (is_new_attempt and state.get("attempt_status") == "new_issue"):
        help_level, repeat_count = FIRST_HELP_LEVEL, 0
    elif next_hint_request and previous_hint_delivered:
        if help_level < max_level:
            help_level += 1
        elif repeat_count < MAX_HINT_REPEATS:
            repeat_count += 1
        else:
            return {"error": _HINT_LIMIT_MESSAGE if state.get("has_reference") else _HINT_LIMIT_NO_REFERENCE_MESSAGE}

    return {
        "help_level": min(help_level, max_level),
        "hint_repeat_count": repeat_count,
        "hint_draft": None,
        "approved_hint": None,
        "review_notes": None,
        "hint_chunks": None,
        "rejected_chunk_ids": [],
        "rejection_count": 0,
        "clarification": None,
    }


def count_rejection(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: zlicza odrzucenie szkicu i pilnuje limitu poprawek."""
    rejection_count = state.get("rejection_count", 0) + 1
    return {
        "rejection_count": rejection_count,
        "error": _REJECTION_LIMIT_MESSAGE if rejection_count >= MAX_REJECTIONS else None,
    }


def deliver_hint(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: przekazuje zatwierdzoną wskazówkę Pośrednikowi i zapisuje ją w historii."""
    hint = state["approved_hint"]
    # przy samej prośbie o dalszą pomoc próba jest już w historii
    attempt = "" if state.get("next_hint_request") and _is_repeated_attempt(state) else state.get("attempt", "")
    return {
        "session_history": [
            HistoryEntry(
                attempt=attempt,
                attempt_status=state["attempt_status"],
                help_level=hint.level,
                hint=hint.text,
                citations=hint.citations,
            )
        ],
        "acl_log": [
            acl(
                state,
                Performative.INFORM,
                AgentName.COORDINATOR,
                AgentName.INTERFACE,
                action="deliver_hint",
                protocol=Protocol.REQUEST,
                hint=hint.model_dump(mode="json"),
            )
        ],
    }


def deliver_summary(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: przekazuje podsumowanie Pośrednikowi i zapisuje rozwiązanie w historii."""
    return {
        "clarification": None,
        "session_history": [HistoryEntry(attempt=state.get("attempt", ""), attempt_status="solved")],
        "acl_log": [
            acl(
                state,
                Performative.INFORM,
                AgentName.COORDINATOR,
                AgentName.INTERFACE,
                action="deliver_summary",
                protocol=Protocol.REQUEST,
                summary=state["summary"].model_dump(mode="json"),
            )
        ],
    }


def deliver_error(state: GraphState) -> dict[str, Any]:
    """Węzeł LangGraph: przekazuje Pośrednikowi komunikat o błędzie (treść zostaje w `error`)."""
    return {
        "acl_log": [
            acl(
                state,
                Performative.FAILURE,
                AgentName.COORDINATOR,
                AgentName.INTERFACE,
                action="deliver_error",
                protocol=Protocol.REQUEST,
                reason=state.get("error"),
            )
        ]
    }
