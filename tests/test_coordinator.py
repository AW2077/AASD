"""Testy jednostkowe SessionCoordinatorAgent."""

from typing import Any

import pytest

from src.agents.coordinator import (
    count_rejection,
    deliver_error,
    deliver_hint,
    deliver_summary,
    plan_hint,
    route_diagnosis,
    route_request,
    route_result,
)
from src.config import MAX_HINT_REPEATS, MAX_REJECTIONS
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.outputs import Citation, DiagnosisResult, HintDraft, SessionSummary
from src.schemas.state import GraphState, HistoryEntry

ATTEMPT = "Liczę żal względem wiersza i wychodzi mi A3."
HINT = HintDraft(level=1, text="Sprawdź definicję żalu.", citations=[Citation(source_file="wdwr02sli.pdf", slide_or_page="str. 14")])


def _state(**extra: Any) -> GraphState:
    """Stan po dostarczeniu wskazówki na poziomie 1."""
    state: GraphState = {
        "session_id": "s1",
        "task": "Z1. Wybierz opcję wg kryterium Savage'a.",
        "attempt": ATTEMPT,
        "attempt_status": "new_issue",
        "diagnosis": DiagnosisResult(task_match="same", matched_task_id="wdwr_zad:Z1", attempt_status="new_issue"),
        "has_reference": True,
        "help_level": 1,
        "hint_repeat_count": 0,
        "approved_hint": HINT,
        "next_hint_request": False,
        "session_history": [HistoryEntry(attempt=ATTEMPT, attempt_status="new_issue", help_level=1, hint=HINT.text)],
        "error": None,
    }
    state.update(extra)  # type: ignore[typeddict-item]
    return state


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"error": "x"}, "error"),
        ({}, "attempt"),
        ({"next_hint_request": True}, "next_hint"),
        ({"next_hint_request": True, "attempt": "Poprawiona próba"}, "attempt"),
        ({"next_hint_request": True, "diagnosis": None}, "attempt"),
        ({"next_hint_request": True, "session_history": []}, "attempt"),
    ],
)
def test_route_request(extra: dict[str, Any], expected: str) -> None:
    assert route_request(_state(**extra)) == expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"error": "x", "attempt_status": "solved"}, "error"),
        ({"attempt_status": "solved"}, "solved"),
        ({"attempt_status": "new_issue"}, "hint"),
        ({"attempt_status": "same_issue"}, "hint"),
        ({"attempt_status": "unclear"}, "hint"),
        (
            {
                "attempt_status": "unclear",
                "diagnosis": DiagnosisResult(
                    task_match="same",
                    matched_task_id="wdwr_zad:Z1",
                    attempt_status="unclear",
                    needs_clarification=True,
                    clarification_question="Od jakiego kroku zacząłeś?",
                ),
            },
            "clarify",
        ),
        (
            {
                "attempt_status": "unclear",
                "diagnosis": {
                    "task_match": "same",
                    "matched_task_id": "wdwr_zad:Z1",
                    "attempt_status": "unclear",
                    "needs_clarification": True,
                    "clarification_question": "Od jakiego kroku zacząłeś?",
                },
            },
            "clarify",
        ),
        (
            {
                "attempt_status": "unclear",
                "diagnosis": DiagnosisResult(
                    task_match="same",
                    matched_task_id="wdwr_zad:Z1",
                    attempt_status="unclear",
                    needs_clarification=True,
                    clarification_question="Od jakiego kroku zacząłeś?",
                ),
                "clarification": "Zacząłem od wzoru.",
            },
            "hint",
        ),
    ],
)
def test_route_diagnosis(extra: dict[str, Any], expected: str) -> None:
    assert route_diagnosis(_state(**extra)) == expected


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"error": "x"}, "error"),
        ({"error": None}, "ok"),
        ({}, "ok"),
    ],
)
def test_route_result(state: GraphState, expected: str) -> None:
    assert route_result(state) == expected


@pytest.mark.parametrize("status", ["new_issue", "same_issue", "unclear"])
def test_first_hint_starts_at_level_1(status: str) -> None:
    state = _state(attempt_status=status, approved_hint=None, session_history=[])
    del state["help_level"]
    assert plan_hint(state)["help_level"] == 1


def test_new_issue_resets_level_and_repeats() -> None:
    out = plan_hint(_state(attempt="Inny błąd", attempt_status="new_issue", help_level=3, hint_repeat_count=2))
    assert (out["help_level"], out["hint_repeat_count"]) == (1, 0)


@pytest.mark.parametrize("status", ["same_issue", "unclear"])
def test_new_attempt_with_known_issue_keeps_level(status: str) -> None:
    assert plan_hint(_state(attempt="Druga próba", attempt_status=status, help_level=2))["help_level"] == 2


@pytest.mark.parametrize(("level", "expected"), [(1, 2), (2, 3)])
def test_next_hint_request_raises_level(level: int, expected: int) -> None:
    out = plan_hint(_state(next_hint_request=True, help_level=level))
    assert (out["help_level"], out["hint_repeat_count"]) == (expected, 0)


@pytest.mark.parametrize(("has_reference", "max_level"), [(True, 3), (False, 2)])
def test_repeat_limit_at_max_level(has_reference: bool, max_level: int) -> None:
    """Bez wzorca rozwiązania poziom 3 jest niedostępny."""
    state = _state(next_hint_request=True, help_level=max_level, has_reference=has_reference)
    for expected_count in range(1, MAX_HINT_REPEATS + 1):
        out = plan_hint(state)
        assert (out["help_level"], out["hint_repeat_count"]) == (max_level, expected_count)
        state["hint_repeat_count"] = out["hint_repeat_count"]
    out = plan_hint(state)
    assert set(out) == {"error"} and "limit wskazówek" in out["error"]


def test_level_is_capped_when_reference_disappears() -> None:
    assert plan_hint(_state(attempt="Druga próba", attempt_status="same_issue", help_level=3, has_reference=False))["help_level"] == 2


@pytest.mark.parametrize(("level", "repeats"), [(2, 0), (3, MAX_HINT_REPEATS)])
def test_undelivered_hint_is_retried_at_same_level(level: int, repeats: int) -> None:
    """Nieudana tura (np. awaria API) nie zużywa poziomu ani limitu wskazówek."""
    out = plan_hint(_state(next_hint_request=True, help_level=level, hint_repeat_count=repeats, approved_hint=None))
    assert (out["help_level"], out["hint_repeat_count"]) == (level, repeats)


def test_plan_hint_clears_previous_turn() -> None:
    out = plan_hint(_state(next_hint_request=True, hint_draft=HINT, review_notes="uwagi", rejection_count=2, clarification="x"))
    assert out["rejection_count"] == 0
    assert all(out[key] is None for key in ("hint_draft", "approved_hint", "review_notes", "clarification"))


def test_count_rejection_stops_at_limit() -> None:
    state = _state(rejection_count=0)
    for count in range(1, MAX_REJECTIONS + 1):
        out = count_rejection(state)
        assert out["rejection_count"] == count
        assert bool(out["error"]) is (count == MAX_REJECTIONS)
        state["rejection_count"] = count


def test_deliver_hint_saves_history_and_informs_interface() -> None:
    out = deliver_hint(_state(session_history=[]))
    entry = out["session_history"][0]
    assert (entry.attempt, entry.hint, entry.help_level, entry.citations) == (ATTEMPT, HINT.text, 1, HINT.citations)
    message = out["acl_log"][0]
    assert (message.performative, message.sender, message.receiver) == (Performative.INFORM, AgentName.COORDINATOR, AgentName.INTERFACE)


def test_deliver_hint_does_not_repeat_attempt_on_next_hint_request() -> None:
    assert deliver_hint(_state(next_hint_request=True))["session_history"][0].attempt == ""
    # ta sama próba wysłana ponownie przez studenta zostaje w historii
    assert deliver_hint(_state())["session_history"][0].attempt == ATTEMPT


def test_deliver_summary_saves_solved_attempt() -> None:
    out = deliver_summary(_state(summary=SessionSummary(summary="Rozwiązano."), clarification="poprzednie"))
    entry = out["session_history"][0]
    assert (entry.attempt, entry.attempt_status, entry.hint) == (ATTEMPT, "solved", None)
    assert out["clarification"] is None
    assert out["acl_log"][0].content["action"] == "deliver_summary"


def test_deliver_error_logs_failure_and_keeps_error() -> None:
    out = deliver_error(_state(error="503 Groq"))
    assert "error" not in out
    message = out["acl_log"][0]
    assert message.performative == Performative.FAILURE and message.receiver == AgentName.INTERFACE
    assert message.content["reason"] == "503 Groq"
