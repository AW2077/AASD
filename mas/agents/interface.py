"""InterfaceAgent (Pośrednik)."""

from langgraph.types import interrupt

from mas.messages import COORDINATOR, INTERFACE, Performative, acl
from mas.state import GraphState

NEXT_HINT_COMMAND = "dalej"


def wait_for_student(state: GraphState, kind: str, prompt: str):
    """Zatrzymuje graf do czasu odpowiedzi studenta.

    Zwraca (tekst, komunikaty). Jeśli sesję wznowiono w nowym procesie,
    komunikaty zawierają wymianę ResumeSession.
    """
    question = prompt
    while True:
        answer = interrupt({"type": kind, "prompt": question})
        text = answer["text"].strip()
        no_hint_yet = text.lower() == NEXT_HINT_COMMAND and (
            kind != "attempt" or state.approved_hint is None
        )
        if text and not no_hint_yet:
            break
        question = f"Najpierw wpisz treść. {prompt}"

    messages = []
    if answer.get("resumed"):
        messages = [
            acl(state, Performative.REQUEST, INTERFACE, COORDINATOR, "ResumeSession",
                session_id=state.session_id),
            acl(state, Performative.INFORM, COORDINATOR, INTERFACE, "ResumeSession",
                session_history=state.session_history.model_dump()),
        ]
    return text, messages


def start_session(state: GraphState) -> dict:
    """Zadanie choreografii: Start lub wznowienie sesji."""
    return {
        "output_to_student": f"Rozpoczęto sesję {state.session_id}.",
        "messages": [
            acl(state, Performative.REQUEST, INTERFACE, COORDINATOR, "SubmitTask",
                task=state.task),
            acl(state, Performative.INFORM, COORDINATOR, INTERFACE, "SubmitTask",
                session_history=state.session_history.model_dump()),
        ],
    }


def handle_attempt(state: GraphState) -> dict:
    """Zadanie choreografii: Obsługa próby studenta."""
    text, messages = wait_for_student(
        state, "attempt",
        f"Opisz swoją próbę (po otrzymaniu wskazówki: '{NEXT_HINT_COMMAND}' = następna).",
    )
    next_hint = text.lower() == NEXT_HINT_COMMAND
    if next_hint:
        action, content = "RequestNextHint", {}
    else:
        action, content = "SubmitAttempt", {"attempt": text}
    messages.append(acl(state, Performative.REQUEST, INTERFACE, COORDINATOR, action, **content))

    return {
        "attempt": state.attempt if next_hint else text,
        "next_hint_requested": next_hint,
        "clarification": None,
        "rejection_count": 0,
        "review_notes": None,
        "messages": messages,
    }
