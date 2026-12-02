"""DiagnosisAgent (Diagnosta). ZAŚLEPKA: reguły na słowach kluczowych zamiast LLM."""

from mas.state import AttemptStatus, GraphState


def diagnose(state: GraphState) -> dict:
    text = (state.clarification or state.attempt).lower()
    error = None
    note = "Diagnoza testowa: student utknął na kolejnym kroku."

    if "poza kursem" in text:
        status, note, error = AttemptStatus.UNCLEAR, None, "Zadanie spoza zakresu kursu."
    elif "nie wiem" in text:
        status, note = AttemptStatus.UNCLEAR, None
    elif "rozwiązane" in text:
        status, note = AttemptStatus.SOLVED, "Zadanie rozwiązane."
    elif state.session_history.hints_given and "nowy" not in text:
        status = AttemptStatus.SAME_ISSUE
    else:
        status = AttemptStatus.NEW_ISSUE

    return {"attempt_status": status, "diagnosis": note, "error": error}
