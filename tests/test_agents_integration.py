"""Test integracyjny komunikacji Diagnosta -> Doradca -> Weryfikator (mock LLM, prawdziwy graf LangGraph).

Koordynator jest tu zaślepką (tylko licznik odrzuceń i routing); właściwy graf należy do Osoby 3.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.models.Collection import Collection
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.diagnosis import diagnosis_node
from src.agents.tutor import _HintLLMOutput, forward_hint, summary_node, tutor_node
from src.agents.verifier import verifier_node
from src.config import MAX_REJECTIONS
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.outputs import DiagnosisResult, SessionSummary, VerificationResult
from src.schemas.state import GraphState

SECRET = "TAJNY_WZORZEC_INTEGRACJA_A2_160"
TASK = (
    "Z1. Dla tabeli zysków wybierz najlepszą opcję A1, A2, A3, A4 zgodnie z kryterium "
    "minimalizacji maksymalnego żalu: Scenariusze 1..5, A1: -100, 160, 40, 200, 0."
)
ATTEMPT = "Liczę żal względem wiersza, wychodzi mi A3 bo ma najmniejszą sumę."


class FakeLLM:
    """Odpowiada kolejkami per schemat; zapisuje prompty per schemat."""

    def __init__(self, **queues: list[Any]) -> None:
        self.queues = queues
        self.prompts: dict[str, list[str]] = {}
        self._name = ""

    def with_structured_output(self, schema: type) -> "FakeLLM":
        clone = FakeLLM(**self.queues)
        clone.prompts = self.prompts
        clone._name = schema.__name__
        return clone

    def invoke(self, messages: list[Any], **_: Any) -> Any:
        self.prompts.setdefault(self._name, []).append(str(messages[-1].content))
        item = self.queues[self._name].pop(0)
        if isinstance(item, Exception):
            raise item
        return item


DIAG_ERR = DiagnosisResult(
    task_match="same", matched_task_id="wdwr_zad:Z1", attempt_status="new_issue", error_location="krok 1", error_description="Żal liczony po wierszu."
)
HINT = _HintLLMOutput(text="Sprawdź, względem czego liczysz żal w kryterium Savage'a.", source_ids=[1])
LEAKY_HINT = _HintLLMOutput(text="Maksymalny żal dla A2 wynosi 320.", source_ids=[1])
OK = VerificationResult(approved=True, reveals_solution=False, consistent_with_materials=True)
NO = VerificationResult(approved=False, reveals_solution=True, consistent_with_materials=True, review_notes="Zdradza wynik.")


@pytest.fixture()
def kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(chroma_dir=tmp_path / "chroma_integration", collection_name="integration")
    col.upsert(
        ids=["task", "ref", "mat"],
        documents=[
            TASK,
            f"{SECRET}: maksymalne żale A1=400, A2=320. Wynik: A2.",
            "Kryterium Savage'a: żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji.",
        ],
        metadatas=[
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "task", "status": "approved", "task_id": "wdwr_zad:Z1"},
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "reference_solution", "status": "approved", "task_id": "wdwr_zad:Z1"},
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 14", "doc_type": "material", "status": "approved"},
        ],
    )
    return col


def _build_graph():
    """Diagnosta -> (solved: podsumowanie | błąd: koniec | wskazówka: Doradca -> Weryfikator -> pętla/koniec)."""

    def coordinator_level(state: GraphState) -> dict[str, Any]:
        return {"help_level": state.get("help_level", 1)}

    def count_rejection(state: GraphState) -> dict[str, Any]:
        count = state.get("rejection_count", 0) + 1
        return {"rejection_count": count, "error": "limit odrzuceń" if count >= MAX_REJECTIONS else None}

    g = StateGraph(GraphState)
    g.add_node("diagnosis", diagnosis_node)
    g.add_node("coordinator_level", coordinator_level)
    g.add_node("tutor", tutor_node)
    g.add_node("verifier", verifier_node)
    g.add_node("count_rejection", count_rejection)
    g.add_node("forward_hint", forward_hint)
    g.add_node("summary", summary_node)
    g.add_edge(START, "diagnosis")
    g.add_conditional_edges(
        "diagnosis",
        lambda s: "error" if s.get("error") else ("solved" if s["attempt_status"] == "solved" else "hint"),
        {"error": END, "solved": "summary", "hint": "coordinator_level"},
    )
    g.add_edge("summary", END)
    g.add_edge("coordinator_level", "tutor")
    g.add_conditional_edges("tutor", lambda s: "error" if s.get("error") else "ok", {"error": END, "ok": "verifier"})
    g.add_conditional_edges(
        "verifier",
        lambda s: "error" if s.get("error") else ("approved" if s.get("approved_hint") else "rejected"),
        {"error": END, "approved": "forward_hint", "rejected": "count_rejection"},
    )
    g.add_conditional_edges("count_rejection", lambda s: "limit" if s.get("error") else "retry", {"limit": END, "retry": "tutor"})
    g.add_edge("forward_hint", END)
    return g.compile(checkpointer=MemorySaver())


def _run(llm: FakeLLM, kb: Collection, attempt: str = ATTEMPT, **state: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    graph = _build_graph()
    config = {"configurable": {"thread_id": "t1", "llm": llm, "collection": kb}}
    result = graph.invoke({"session_id": "s1", "task": TASK, "attempt": attempt, **state}, config)
    return result, config


def _trail(result: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(m.performative.value, m.sender.value, m.receiver.value) for m in result["acl_log"]]


def test_happy_path_full_acl_trail_and_no_leak(kb: Collection) -> None:
    llm = FakeLLM(DiagnosisResult=[DIAG_ERR], _HintLLMOutput=[HINT], VerificationResult=[OK])
    result, _ = _run(llm, kb)

    assert result["approved_hint"].citations[0].source_file == "wdwr02sli.pdf"
    trail = _trail(result)
    D, T, V, C = AgentName.DIAGNOSIS.value, AgentName.TUTOR.value, AgentName.VERIFIER.value, AgentName.COORDINATOR.value
    for expected in [
        (Performative.INFORM.value, D, C),  # diagnosis_completed
        (Performative.PROPOSE.value, T, V),  # szkic do weryfikacji
        (Performative.ACCEPT_PROPOSAL.value, V, T),
        (Performative.INFORM.value, T, C),  # HintResponse
    ]:
        assert expected in trail
    assert trail.index((Performative.PROPOSE.value, T, V)) < trail.index((Performative.ACCEPT_PROPOSAL.value, V, T))
    # WF-4: wzorzec nie wycieka do stanu ani logu; Doradca go nie widzi, Diagnosta i Weryfikator tak.
    assert SECRET not in json.dumps({k: v for k, v in result.items() if k != "acl_log"}, default=str)
    assert SECRET not in json.dumps([m.model_dump(mode="json") for m in result["acl_log"]])
    assert SECRET not in llm.prompts["_HintLLMOutput"][0]
    assert SECRET in llm.prompts["DiagnosisResult"][0]
    assert SECRET in llm.prompts["VerificationResult"][0]


def test_reject_then_approve_passes_review_notes_to_tutor(kb: Collection) -> None:
    llm = FakeLLM(DiagnosisResult=[DIAG_ERR], _HintLLMOutput=[LEAKY_HINT, HINT], VerificationResult=[NO, OK])
    result, _ = _run(llm, kb)
    assert result["approved_hint"] is not None and result["rejection_count"] == 1
    assert "Zdradza wynik." in llm.prompts["_HintLLMOutput"][1]  # WF-6/7 -> WF-5 pętla poprawek
    performatives = [p for p, *_ in _trail(result)]
    assert performatives.count(Performative.PROPOSE.value) == 2 and Performative.REJECT_PROPOSAL.value in performatives


def test_gotowiec_blocked_by_verifier_even_if_llm_approves(kb: Collection) -> None:
    llm = FakeLLM(DiagnosisResult=[DIAG_ERR], _HintLLMOutput=[LEAKY_HINT, HINT], VerificationResult=[OK, OK])
    result, _ = _run(llm, kb)
    assert "320" not in result["approved_hint"].text  # pierwszy szkic odrzucony kontrolą liczb


def test_rejection_limit_escalates(kb: Collection) -> None:
    llm = FakeLLM(DiagnosisResult=[DIAG_ERR], _HintLLMOutput=[LEAKY_HINT] * MAX_REJECTIONS, VerificationResult=[NO] * MAX_REJECTIONS)
    result, _ = _run(llm, kb)
    assert result.get("approved_hint") is None and result["error"] == "limit odrzuceń"


def test_level3_without_reference_escalates_wf10(kb: Collection) -> None:
    none_diag = DiagnosisResult(task_match="none", attempt_status="new_issue", error_description="x")
    llm = FakeLLM(DiagnosisResult=[none_diag], _HintLLMOutput=[HINT], VerificationResult=[OK])
    result, _ = _run(llm, kb, attempt="inna treść zadania zupełnie spoza banku, więc brak wzorca", help_level=3, task="Zadanie spoza banku o grach.")
    assert "poziom 3" in result["error"]
    assert "VerificationResult" not in llm.prompts  # Weryfikator nie został uruchomiony
    assert _trail(result)[-1][0] == Performative.FAILURE.value


def test_solved_goes_to_summary(kb: Collection) -> None:
    solved = DiagnosisResult(task_match="same", matched_task_id="wdwr_zad:Z1", attempt_status="solved")
    summary = SessionSummary(summary="Rozwiązano.", key_concepts=["Savage"])
    result, _ = _run(FakeLLM(DiagnosisResult=[solved], SessionSummary=[summary]), kb)
    assert result["summary"] == summary and not result.get("hint_draft")


def test_clarification_interrupt_then_hint(kb: Collection) -> None:
    llm = FakeLLM(DiagnosisResult=[DIAG_ERR], _HintLLMOutput=[HINT], VerificationResult=[OK])
    graph = _build_graph()
    config = {"configurable": {"thread_id": "t2", "llm": llm, "collection": kb}}
    paused = graph.invoke({"session_id": "s1", "task": TASK, "attempt": "nie wiem"}, config)
    assert paused["__interrupt__"][0].value["agent"] == "DiagnosisAgent"
    final = graph.invoke(Command(resume="Liczę żal po wierszu i wychodzi mi A3."), config)
    assert final["approved_hint"] is not None
    assert "Doprecyzowanie studenta" in final["attempt"]


@pytest.mark.parametrize("failing", ["DiagnosisResult", "_HintLLMOutput", "VerificationResult"])
def test_llm_failure_in_any_agent_stops_with_failure(kb: Collection, failing: str) -> None:
    queues: dict[str, list[Any]] = {"DiagnosisResult": [DIAG_ERR], "_HintLLMOutput": [HINT], "VerificationResult": [OK]}
    queues[failing] = [RuntimeError("503 Groq")]
    result, _ = _run(FakeLLM(**queues), kb)
    assert "503 Groq" in result["error"] and result.get("approved_hint") is None
    assert _trail(result)[-1][0] == Performative.FAILURE.value
