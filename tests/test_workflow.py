"""Testy pełnego grafu sesji (mock LLM, prawdziwe węzły agentów)."""

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.models.Collection import Collection
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.agents.diagnosis import _DiagnosisLLMOutput, _SubgoalEvaluation
from src.agents.tutor import _HintLLMOutput
from src.agents.verifier import _VerifierLLMOutput
from src.config import MAX_REJECTIONS
from src.graph.workflow import build_graph
from src.knowledge_base.curator import get_chroma_collection
from src.schemas import CHECKPOINT_TYPES
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.outputs import AttemptStatus, SessionSummary

TASK = "Z1. Dla tabeli zysków wybierz najlepszą opcję A1, A2, A3, A4 zgodnie z kryterium minimalizacji maksymalnego żalu."
ATTEMPT = "Liczę żal względem wiersza, wychodzi mi A3 bo ma najmniejszą sumę."

_CHECKS = dict(objective_direction_ok=True, definition_accuracy_ok=True, requested_parts_ok=True, is_substantively_new=True)
EVIDENCE = "żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji"
OK = _VerifierLLMOutput(evidence_from_source=EVIDENCE, reveals_solution=False, consistent_with_materials=True, **_CHECKS)
NO = _VerifierLLMOutput(evidence_from_source=EVIDENCE, reveals_solution=True, consistent_with_materials=True, review_notes="Zdradza wynik.", **_CHECKS)
SUMMARY = SessionSummary(summary="Rozwiązano.", key_concepts=["minimalizacja maksymalnego żalu"])


def _diag(status: AttemptStatus = "new_issue") -> _DiagnosisLLMOutput:
    if status == "solved":
        subgoal = "Wyznaczenie najlepszej opcji metodą Savage'a"
        return _DiagnosisLLMOutput(
            task_match="same",
            matched_task_id="wdwr_zad:Z1",
            attempt_status="solved",
            subgoals=[subgoal],
            evaluations=[
                _SubgoalEvaluation(
                    subgoal=subgoal,
                    valid_method=True,
                    complete_work=True,
                    has_placeholder_or_gap=False,
                    has_final_answer=True,
                )
            ],
        )
    return _DiagnosisLLMOutput(task_match="same", matched_task_id="wdwr_zad:Z1", attempt_status=status)


def _hint(text: str) -> _HintLLMOutput:
    return _HintLLMOutput(text=text, source_ids=[1])


class FakeLLM:
    """Mock LLM: osobna kolejka odpowiedzi na każdy schemat."""

    def __init__(self, diagnoses: list[Any] = (), hints: list[Any] = (), verdicts: list[Any] = (), summaries: list[Any] = ()) -> None:
        self.queues = {
            _DiagnosisLLMOutput: list(diagnoses),
            _HintLLMOutput: list(hints),
            _VerifierLLMOutput: list(verdicts),
            SessionSummary: list(summaries),
        }

    def with_structured_output(self, schema: type) -> "_FakeRunnable":
        return _FakeRunnable(self.queues[schema])


class _FakeRunnable:
    def __init__(self, queue: list[Any]) -> None:
        self._queue = queue

    def invoke(self, _: list[Any]) -> Any:
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture()
def kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(chroma_dir=tmp_path / "chroma_workflow", collection_name="workflow")
    col.upsert(
        ids=["task", "ref", "mat"],
        documents=[
            TASK,
            "Maksymalne żale A1=400, A2=320. Wynik: A2.",
            "Kryterium Savage'a: żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji.",
        ],
        metadatas=[
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "task", "status": "approved", "task_id": "wdwr_zad:Z1"},
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "reference_solution", "status": "approved", "task_id": "wdwr_zad:Z1"},
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 14", "doc_type": "material", "status": "approved"},
        ],
    )
    return col


class Session:
    """Wysyła tury do grafu w taki sam sposób jak interfejs Streamlit."""

    def __init__(self, llm: FakeLLM, kb: Collection, checkpointer: Any = None) -> None:
        self.graph = build_graph(checkpointer or MemorySaver())
        self.config = {"configurable": {"thread_id": "s1", "llm": llm, "collection": kb}}

    def submit(self, attempt: str = ATTEMPT, next_hint: bool = False) -> dict[str, Any]:
        return self.graph.invoke({"session_id": "s1", "task": TASK, "attempt": attempt, "next_hint_request": next_hint}, self.config)

    def more_help(self) -> dict[str, Any]:
        return self.submit(self.graph.get_state(self.config).values["attempt"], next_hint=True)


def test_session_from_first_hint_to_summary(kb: Collection) -> None:
    llm = FakeLLM([_diag(), _diag("solved")], [_hint("Wskazówka 1"), _hint("Wskazówka 2")], [OK, OK], [SUMMARY])
    session = Session(llm, kb)

    first = session.submit()
    assert (first["help_level"], first["approved_hint"].text) == (1, "Wskazówka 1")
    second = session.more_help()
    assert (second["help_level"], second["approved_hint"].text) == (2, "Wskazówka 2")
    final = session.submit("Liczę żal względem maksimum kolumny i wychodzi A2.")

    assert final["summary"] == SUMMARY and final["error"] is None
    history = [(entry.attempt_status, entry.hint) for entry in final["session_history"]]
    assert history == [("new_issue", "Wskazówka 1"), ("new_issue", "Wskazówka 2"), ("solved", None)]
    assert final["session_history"][1].attempt == ""
    assert final["session_history"][0].citations[0].source_file == "wdwr02sli.pdf"
    delivered = [m.content["action"] for m in final["acl_log"] if m.sender == AgentName.COORDINATOR and m.receiver == AgentName.INTERFACE]
    assert delivered == ["deliver_hint", "deliver_hint", "deliver_summary"]


def test_more_help_with_changed_attempt_is_diagnosed_first(kb: Collection) -> None:
    llm = FakeLLM([_diag(), _diag("same_issue")], [_hint("A"), _hint("B")], [OK, OK])
    session = Session(llm, kb)
    session.submit()
    result = session.submit("Nadal liczę żal po wierszu, wychodzi A3.", next_hint=True)
    assert not llm.queues[_DiagnosisLLMOutput]
    assert result["help_level"] == 2
    assert result["session_history"][-1].attempt.startswith("Nadal")


def test_rejection_count_resets_between_turns(kb: Collection) -> None:
    rejected_twice = [NO] * (MAX_REJECTIONS - 1) + [OK]
    llm = FakeLLM([_diag()], [_hint("x")] * (2 * MAX_REJECTIONS), rejected_twice * 2)
    session = Session(llm, kb)
    for result in (session.submit(), session.more_help()):
        assert result["error"] is None
        assert result["rejection_count"] == MAX_REJECTIONS - 1


def test_rejection_limit_ends_turn_and_session_continues(kb: Collection) -> None:
    llm = FakeLLM([_diag(), _diag("same_issue")], [_hint("x")] * (MAX_REJECTIONS + 1), [NO] * MAX_REJECTIONS + [OK])
    session = Session(llm, kb)
    failed = session.submit()
    assert "limit odrzuceń" in failed["error"]
    assert failed["approved_hint"] is None and not failed["session_history"]
    assert (failed["acl_log"][-1].performative, failed["acl_log"][-1].receiver) == (Performative.FAILURE, AgentName.INTERFACE)

    retried = session.more_help()
    assert retried["error"] is None and retried["help_level"] == 1
    assert retried["session_history"][0].attempt == ATTEMPT


def test_missing_reference_keeps_level_2(kb: Collection) -> None:
    """Zadanie z banku bez wzorca nie może dostać wskazówki na poziomie 3."""
    kb.delete(ids=["ref"])
    session = Session(FakeLLM([_diag()], [_hint("x")] * 3, [OK] * 3), kb)
    session.submit()
    assert [session.more_help()["help_level"] for _ in range(2)] == [2, 2]


def test_clarification_pause_and_resume(kb: Collection) -> None:
    session = Session(FakeLLM([_diag()], [_hint("x"), _hint("y")], [OK, OK]), kb)
    paused = session.submit("nie wiem")
    assert paused["__interrupt__"][0].value["workflow"] == "WF-3"
    result = session.graph.invoke(Command(resume="Liczę żal po wierszu i wychodzi mi A3."), session.config)
    assert result["approved_hint"] is not None
    assert "Doprecyzowanie studenta" in result["session_history"][0].attempt
    assert session.more_help()["help_level"] == 2


@pytest.mark.parametrize("failing", [_DiagnosisLLMOutput, _HintLLMOutput, _VerifierLLMOutput])
def test_agent_failure_is_reported_and_next_turn_recovers(kb: Collection, failing: type) -> None:
    llm = FakeLLM([_diag()] * 2, [_hint("x")] * 2, [OK] * 2)
    llm.queues[failing].insert(0, RuntimeError("503 Groq"))
    session = Session(llm, kb)
    failed = session.submit()
    assert failed["error"] and not failed["session_history"]
    assert failed["acl_log"][-1].content["action"] == "deliver_error"
    assert "503 Groq" not in failed["error"]
    assert any("503 Groq" in str(m.content.get("technical_reason", "")) for m in failed["acl_log"])

    recovered = session.submit()
    assert recovered["error"] is None and recovered["approved_hint"] is not None


def test_failed_summary_can_be_retried(kb: Collection) -> None:
    session = Session(FakeLLM([_diag("solved")] * 2, summaries=[RuntimeError("503 Groq"), SUMMARY]), kb)
    failed = session.submit()
    assert failed["error"] and "503 Groq" not in failed["error"]
    assert session.submit()["summary"] == SUMMARY


def test_interface_error_ends_turn(kb: Collection) -> None:
    session = Session(FakeLLM(), kb)
    result = session.graph.invoke({"session_id": "s1", "task": " ", "attempt": ATTEMPT}, session.config)
    assert result["error"] and result["acl_log"][-1].sender == AgentName.INTERFACE


def test_session_is_restored_from_sqlite(kb: Collection, tmp_path: Path) -> None:
    llm = FakeLLM([_diag()], [_hint("x"), _hint("y")], [OK, OK])

    def open_session() -> tuple[sqlite3.Connection, Session]:
        connection = sqlite3.connect(tmp_path / "checkpoints.sqlite", check_same_thread=False)
        serde = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
        return connection, Session(llm, kb, SqliteSaver(connection, serde=serde))

    connection, session = open_session()
    session.submit()
    connection.close()

    connection, session = open_session()
    result = session.more_help()
    connection.close()
    assert result["help_level"] == 2
    assert [entry.hint for entry in result["session_history"]] == ["x", "y"]
