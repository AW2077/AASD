from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.interface import interface_node
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.state import GraphState


class FakeOCRLLM:
    def __init__(self, text: str = "Rozwiąż równanie 2x + 4 = 0", fail: bool = False) -> None:
        self.text = text
        self.fail = fail

    def invoke(self, _messages: Any) -> Any:
        if self.fail:
            raise RuntimeError("OCR API unavailable")
        return SimpleNamespace(content=self.text)


def test_text_submission_creates_fipa_acl_messages() -> None:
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


def test_ocr_interrupt_and_resume_flow() -> None:
    builder = StateGraph(GraphState)
    builder.add_node("interface", interface_node)
    builder.add_edge(START, "interface")
    builder.add_edge("interface", END)
    graph = builder.compile(checkpointer=MemorySaver())

    config = {
        "configurable": {
            "thread_id": "test-ocr-1",
            "ocr_llm": FakeOCRLLM(text="Rozwiąż 2x^2 - 5x + 2 = 0"),
        }
    }

    # 1. Wywołanie ze zdjęciem zatrzymuje graf na interrupt()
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

    # 2. Wznowienie po poprawce studenta czyści image_bytes i wysyła REQUEST do Koordynatora
    final_state = graph.invoke(
        Command(
            resume={
                "task": "Rozwiąż 2x^2 - 5x + 2 = 0 (poprawione)",
                "attempt": "Policzyłem deltę = 9",
            }
        ),
        config,
    )

    assert final_state["error"] is None
    assert final_state["task"] == "Rozwiąż 2x^2 - 5x + 2 = 0 (poprawione)"
    assert final_state["image_bytes"] is None
    assert final_state["acl_log"][-1].receiver == AgentName.COORDINATOR
    assert final_state["acl_log"][-1].content["from_ocr"] is True
