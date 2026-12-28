from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.interface import interface_node
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.state import GraphState, HistoryEntry


class FakeOCRLLM:
    def __init__(self, text: str = "Rozwiąż równanie 2x + 4 = 0", fail: bool = False) -> None:
        self.text = text
        self.fail = fail
        self.calls = 0

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        if self.fail:
            raise RuntimeError("OCR API unavailable")
        return SimpleNamespace(content=self.text)


def _build_interface_graph():
    builder = StateGraph(GraphState)
    builder.add_node("interface", interface_node)
    builder.add_edge(START, "interface")
    builder.add_edge("interface", END)
    return builder.compile(checkpointer=MemorySaver())


def test_first_turn_text_submission_logs_submit_task() -> None:
    state: GraphState = {
        "session_id": "test-text-1",
        "task": "Oblicz pochodną f(x) = x^2 * sin(x).",
        "attempt": "Policzyłem 2x * cos(x).",
        "next_hint_request": False,
    }

    result = interface_node(state)

    assert result["error"] is None
    assert result["task"] == "Oblicz pochodną f(x) = x^2 * sin(x)."
    assert result["attempt"] == "Policzyłem 2x * cos(x)."
    assert len(result["acl_log"]) == 2
    assert result["acl_log"][0].sender == AgentName.STUDENT
    assert result["acl_log"][0].receiver == AgentName.INTERFACE
    assert result["acl_log"][1].sender == AgentName.INTERFACE
    assert result["acl_log"][1].receiver == AgentName.COORDINATOR
    assert result["acl_log"][1].performative == Performative.REQUEST
    assert result["acl_log"][1].content["action"] == "submit_task"


def test_followup_turn_logs_submit_attempt() -> None:
    state: GraphState = {
        "session_id": "test-text-2",
        "task": "Oblicz pochodną f(x) = x^2 * sin(x).",
        "attempt": "Poprawiłem: 2x * sin(x) + x^2 * cos(x).",
        "next_hint_request": False,
        "session_history": [
            HistoryEntry(attempt="Policzyłem 2x * cos(x).", attempt_status="new_issue")
        ],
    }

    result = interface_node(state)

    assert result["error"] is None
    assert result["acl_log"][1].content["action"] == "submit_attempt"


def test_next_hint_request_sets_correct_action() -> None:
    state: GraphState = {
        "session_id": "test-hint-1",
        "task": "Wyznacz granicę ciągu.",
        "attempt": "Utknąłem przy skracaniu.",
        "next_hint_request": True,
    }

    result = interface_node(state)

    assert result["error"] is None
    assert result["acl_log"][1].content["action"] == "request_next_hint"
    assert result["acl_log"][1].content["next_hint_request"] is True


def test_empty_task_returns_failure_acl() -> None:
    state: GraphState = {
        "session_id": "test-err-1",
        "task": "   ",
        "attempt": "",
    }

    result = interface_node(state)

    assert result["error"] is not None
    assert "Treść zadania nie może być pusta" in result["error"]
    assert len(result["acl_log"]) == 1
    assert result["acl_log"][0].performative == Performative.FAILURE
    assert result["acl_log"][0].content["action"] == "interface_failed"


def test_ocr_interrupt_and_resume_flow_runs_ocr_once() -> None:
    graph = _build_interface_graph()
    ocr_llm = FakeOCRLLM(text="Rozwiąż 2x^2 - 5x + 2 = 0")
    config = {"configurable": {"thread_id": "test-ocr-1", "ocr_llm": ocr_llm}}

    graph.invoke(
        {
            "session_id": "test-ocr-1",
            "task": "",
            "attempt": "Policzyłem deltę = 9",
            "image_bytes": b"fake-png-bytes",
            "image_mime_type": "image/png",
        },
        config,
    )

    snapshot = graph.get_state(config)
    assert snapshot.interrupts
    payload = snapshot.interrupts[0].value
    assert payload["recognized_text"] == "Rozwiąż 2x^2 - 5x + 2 = 0"
    assert ocr_llm.calls == 1

    final_state = graph.invoke(
        Command(
            resume={
                "task": "Rozwiąż 2x^2 - 5x + 2 = 0 (poprawione)",
                "attempt": "Policzyłem deltę = 9",
            }
        ),
        config,
    )

    assert ocr_llm.calls == 1
    assert final_state["error"] is None
    assert final_state["task"] == "Rozwiąż 2x^2 - 5x + 2 = 0 (poprawione)"
    assert final_state["recognized_text"] == "Rozwiąż 2x^2 - 5x + 2 = 0"
    assert final_state["image_bytes"] is None
    assert final_state["acl_log"][-1].receiver == AgentName.COORDINATOR
    assert final_state["acl_log"][-1].content["from_ocr"] is True


def test_ocr_empty_confirmed_task_returns_failure() -> None:
    graph = _build_interface_graph()
    ocr_llm = FakeOCRLLM(text="Rozwiąż 2x = 4")
    config = {"configurable": {"thread_id": "test-ocr-empty", "ocr_llm": ocr_llm}}

    graph.invoke(
        {
            "session_id": "test-ocr-empty",
            "task": "",
            "attempt": "",
            "image_bytes": b"fake-png-bytes-2",
            "image_mime_type": "image/png",
        },
        config,
    )

    final_state = graph.invoke(
        Command(resume={"task": "   ", "attempt": ""}),
        config,
    )

    assert final_state["error"] is not None
    assert "nie może być pusta" in final_state["error"]
    assert final_state["acl_log"][-1].performative == Performative.FAILURE


def test_ocr_api_error_returns_failure() -> None:
    graph = _build_interface_graph()
    ocr_llm = FakeOCRLLM(fail=True)
    config = {"configurable": {"thread_id": "test-ocr-fail", "ocr_llm": ocr_llm}}

    final_state = graph.invoke(
        {
            "session_id": "test-ocr-fail",
            "task": "",
            "attempt": "",
            "image_bytes": b"fake-png-bytes-3",
            "image_mime_type": "image/png",
        },
        config,
    )

    assert final_state["error"] is not None
    assert "OCR API unavailable" in final_state["error"]
    assert final_state["acl_log"][-1].performative == Performative.FAILURE