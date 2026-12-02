"""SessionCoordinatorAgent (Koordynator sesji)."""

from mas.agents import diagnosis, tutor
from mas.agents.interface import wait_for_student
from mas.messages import COORDINATOR, DIAGNOSIS, INTERFACE, TUTOR, Performative, acl
from mas.state import (
    MAX_HELP_LEVEL,
    MAX_HINT_REPEATS,
    MIN_HELP_LEVEL,
    AttemptStatus,
    GraphState,
    SessionHistory,
)


def _escalate(state: GraphState) -> dict:
    """RequestNextHint: ten sam problem, więc poziom rośnie bez nowej diagnozy."""
    update = {"attempt_status": AttemptStatus.SAME_ISSUE}
    if state.help_level < MAX_HELP_LEVEL:
        update["help_level"] = state.help_level + 1
    elif state.hint_repeat_count < MAX_HINT_REPEATS:
        update["hint_repeat_count"] = state.hint_repeat_count + 1
    else:
        update["error"] = "Wyczerpano limit wskazówek na poziomie 3. Spróbuj samodzielnie."
    return update


def analyze_attempt(state: GraphState) -> dict:
    """Zadanie choreografii: Analiza próby."""
    if state.next_hint_requested:
        return _escalate(state)

    request = acl(state, Performative.REQUEST, COORDINATOR, DIAGNOSIS, "DiagnosisRequest",
                  task=state.task, attempt=state.attempt, clarification=state.clarification)
    result = diagnosis.diagnose(state)
    response = acl(state, Performative.INFORM, DIAGNOSIS, COORDINATOR, "DiagnosisResponse",
                   **{**result, "attempt_status": result["attempt_status"].value})

    status = result["attempt_status"]
    update = {
        "attempt_status": status,
        "diagnosis": result["diagnosis"],
        "error": result["error"],
        "messages": [request, response],
    }
    if status == AttemptStatus.NEW_ISSUE:
        update |= {"help_level": MIN_HELP_LEVEL, "hint_repeat_count": 0}
    if status != AttemptStatus.UNCLEAR:
        history = state.session_history
        update["session_history"] = SessionHistory(
            attempts=[*history.attempts, state.attempt],
            hints_given=history.hints_given,
        )
    return update


def route_diagnosis(state: GraphState) -> str:
    """Bramka: Wynik diagnozy?"""
    if state.error:
        return "brak materiałów / błąd"
    if state.attempt_status == AttemptStatus.UNCLEAR:
        return "próba niejasna"
    if state.attempt_status == AttemptStatus.SOLVED:
        return "rozwiązane zadanie"
    return "wymagana wskazówka"


def request_clarification(state: GraphState) -> dict:
    """Zadanie choreografii: Poproś o wyjaśnienie."""
    question = "Doprecyzuj, na którym etapie obliczeń utknąłeś."
    text, resumed = wait_for_student(state, "clarification", question)
    return {
        "clarification": text,
        "messages": [
            *resumed,
            acl(state, Performative.REQUEST, DIAGNOSIS, COORDINATOR, "ClarificationRequest",
                question=question),
            acl(state, Performative.REQUEST, COORDINATOR, INTERFACE, "ClarificationRequest",
                question=question),
            acl(state, Performative.INFORM, INTERFACE, COORDINATOR, "ClarificationResponse",
                clarification=text),
            acl(state, Performative.INFORM, COORDINATOR, DIAGNOSIS, "ClarificationResponse",
                clarification=text),
        ],
    }


def write_hint(state: GraphState) -> dict:
    """Zadanie choreografii: Napisz wskazówkę."""
    return {
        "hint_draft": tutor.draft_hint(state),
        "approved_hint": None,
        "messages": [
            acl(state, Performative.REQUEST, COORDINATOR, TUTOR, "HintRequest",
                diagnosis=state.diagnosis, help_level=state.help_level,
                review_notes=state.review_notes),
        ],
    }


def deliver_hint(state: GraphState) -> dict:
    """Zadanie choreografii: Dostarcz wskazówkę."""
    history = state.session_history
    return {
        "output_to_student": f"Wskazówka (poziom {state.help_level}): {state.approved_hint}",
        "session_history": SessionHistory(
            attempts=history.attempts,
            hints_given=[*history.hints_given, state.approved_hint],
        ),
        "messages": [
            acl(state, Performative.INFORM, COORDINATOR, INTERFACE, "DeliverHint",
                hint=state.approved_hint, help_level=state.help_level),
        ],
    }


def prepare_summary(state: GraphState) -> dict:
    """Zadanie choreografii: Przygotuj podsumowanie."""
    summary = tutor.summarize(state)
    return {
        "summary": summary,
        "messages": [
            acl(state, Performative.REQUEST, COORDINATOR, TUTOR, "SummaryRequest",
                task=state.task, attempt=state.attempt),
            acl(state, Performative.INFORM, TUTOR, COORDINATOR, "SummaryResponse",
                summary=summary),
        ],
    }


def deliver_summary(state: GraphState) -> dict:
    """Zadanie choreografii: Dostarcz podsumowanie."""
    return {
        "output_to_student": f"Podsumowanie: {state.summary}",
        "messages": [
            acl(state, Performative.INFORM, COORDINATOR, INTERFACE, "DeliverSummary",
                summary=state.summary),
        ],
    }


def deliver_error(state: GraphState) -> dict:
    """Zadanie choreografii: Przekaż komunikat o błędzie."""
    return {
        "output_to_student": f"Nie mogę dalej pomóc: {state.error}",
        "messages": [
            acl(state, Performative.FAILURE, COORDINATOR, INTERFACE, "DeliverError",
                reason=state.error),
        ],
    }
