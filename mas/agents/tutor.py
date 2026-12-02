"""TutorAgent (Doradca). ZAŚLEPKA: szablony tekstu zamiast LLM."""

from mas.messages import COORDINATOR, DIAGNOSIS, TUTOR, Performative, acl
from mas.state import GraphState

_LEVELS = {
    1: "kierunek rozwiązania",
    2: "metoda lub następny krok",
    3: "rozpisany następny krok bez wyniku",
}


def draft_hint(state: GraphState) -> str:
    number = len(state.session_history.hints_given) + 1
    revision = f", poprawka {state.rejection_count}" if state.rejection_count else ""
    return f"[testowa nr {number}{revision}] {_LEVELS[state.help_level]}"


def summarize(state: GraphState) -> str:
    return f"[testowe] Rozwiązano po {len(state.session_history.hints_given)} wskazówkach."


def forward_hint(state: GraphState) -> dict:
    """Zadanie choreografii: Przekaż zatwierdzoną wskazówkę."""
    return {
        "messages": [
            acl(state, Performative.INFORM, TUTOR, COORDINATOR, "HintResponse",
                hint=state.approved_hint),
        ],
    }


def report_error(state: GraphState) -> dict:
    """Zadanie choreografii: Zgłoś błąd (Diagnosta lub Doradca)."""
    # Błąd z limitu odrzuceń zgłasza Doradca, pozostałe w tej wersji Diagnosta.
    sender = TUTOR if state.rejection_count else DIAGNOSIS
    if state.next_hint_requested and not state.rejection_count:
        return {}  # limit wykrył sam Koordynator
    return {
        "messages": [
            acl(state, Performative.FAILURE, sender, COORDINATOR, "ReportError",
                reason=state.error),
        ],
    }
