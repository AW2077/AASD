"""Testy TutorAgent (WF-4, WF-5, WF-9, WF-10)."""

from pathlib import Path
from typing import Any

import pytest
from chromadb.api.models.Collection import Collection
from langchain_core.messages import BaseMessage

from src.agents.tutor import _HintLLMOutput, forward_hint, summary_node, tutor_node
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.fipa_acl import AgentName, Performative
from src.schemas.outputs import Citation, DiagnosisResult, HintDraft, SessionSummary
from src.schemas.state import GraphState, HistoryEntry

SECRET_MARKER = "TAJNY_WZORZEC_TUTOR_A2_160"
TASK = "Z1. Wybierz opcję A1..A4 wg kryterium minimalizacji maksymalnego żalu."


class FakeLLM:
    """Mock LLM: zwraca zadane odpowiedzi wg schematu i zapisuje prompty."""

    def __init__(self, hint: _HintLLMOutput | None = None, summary: SessionSummary | None = None, error: Exception | None = None) -> None:
        self.hint, self.summary, self.error = hint, summary, error
        self.prompts: list[list[BaseMessage]] = []

    def with_structured_output(self, schema: type[Any]) -> "FakeLLM":
        self._schema = schema
        return self

    def invoke(self, messages: list[BaseMessage], **_: Any) -> Any:
        self.prompts.append(messages)
        if self.error:
            raise self.error
        return self.hint if self._schema is _HintLLMOutput else self.summary

    @property
    def human_prompt(self) -> str:
        return str(self.prompts[-1][-1].content)


@pytest.fixture()
def kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(chroma_dir=tmp_path / "chroma_tutor", collection_name="tutor_tests")
    col.upsert(
        ids=["m1", "m2", "ref1"],
        documents=[
            "Kryterium Savage'a: żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji.",
            "Kryterium Walda wybiera decyzję o najlepszym najgorszym wyniku.",
            f"{SECRET_MARKER}: optymalna decyzja to A2, maksymalny żal 160.",
        ],
        metadatas=[
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 14", "doc_type": "material", "status": "approved"},
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 9", "doc_type": "material", "status": "approved"},
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "reference_solution", "status": "approved", "task_id": "wdwr_zad:Z1"},
        ],
    )
    return col


def _diag(task_match: str = "same") -> DiagnosisResult:
    return DiagnosisResult(
        task_match=task_match,  # type: ignore[arg-type]
        matched_task_id="wdwr_zad:Z1" if task_match != "none" else None,
        attempt_status="new_issue",
        error_location="krok 2",
        error_description="Student liczy żal względem wiersza zamiast kolumny.",
    )


def _state(level: int = 1, task_match: str = "same", **extra: Any) -> GraphState:
    state: GraphState = {
        "session_id": "s1",
        "task": TASK,
        "attempt": "A2 bo najmniejsze maksimum w wierszu",
        "help_level": level,  # type: ignore[typeddict-item]
        "diagnosis": _diag(task_match),
    }
    state.update(extra)  # type: ignore[typeddict-item]
    return state


def _cfg(llm: FakeLLM, kb: Collection) -> dict[str, Any]:
    return {"configurable": {"llm": llm, "collection": kb}}


def _hint_llm(ids: list[int] | None = None) -> FakeLLM:
    return FakeLLM(hint=_HintLLMOutput(text="Zastanów się, względem czego liczy się żal w kryterium Savage'a.", source_ids=ids or [1]))


@pytest.mark.parametrize("level", [1, 2, 3])
def test_hint_levels_cite_real_material_and_never_see_reference(kb: Collection, level: int) -> None:
    llm = _hint_llm()
    out = tutor_node(_state(level), _cfg(llm, kb))  # type: ignore[arg-type]

    draft = out["hint_draft"]
    assert isinstance(draft, HintDraft) and draft.level == level
    assert draft.citations and all(c.source_file == "wdwr02sli.pdf" for c in draft.citations)
    assert f"POZIOM {level}" in llm.human_prompt
    assert SECRET_MARKER not in llm.human_prompt  # WF-4: Doradca nie widzi wzorca
    assert out["error"] is None


def test_citations_come_from_metadata_not_llm_text(kb: Collection) -> None:
    llm = _hint_llm(ids=[1, 99])  # 99 nie istnieje – ignorowane
    out = tutor_node(_state(2), _cfg(llm, kb))  # type: ignore[arg-type]
    assert len(out["hint_draft"].citations) == 1


def test_all_invalid_source_ids_is_wf10_failure(kb: Collection) -> None:
    out = tutor_node(_state(1), _cfg(_hint_llm(ids=[42]), kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and "źródła" in out["error"]
    assert out["acl_log"][-1].performative == Performative.FAILURE


def test_level3_blocked_without_reference_wf10(kb: Collection) -> None:
    llm = _hint_llm()
    out = tutor_node(_state(3, task_match="none"), _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and "poziom 3" in out["error"]
    assert not llm.prompts  # LLM nie został nawet wywołany
    assert out["acl_log"][-1].performative == Performative.FAILURE


def test_levels_1_2_allowed_without_reference(kb: Collection) -> None:
    out = tutor_node(_state(2, task_match="none"), _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is not None


def test_no_materials_is_wf10_failure(tmp_path: Path) -> None:
    empty = get_chroma_collection(chroma_dir=tmp_path / "empty", collection_name="empty")
    out = tutor_node(_state(1), _cfg(_hint_llm(), empty))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and "materiałów" in out["error"]


def test_revision_includes_review_notes_and_previous_hints(kb: Collection) -> None:
    previous = HintDraft(level=1, text="STARY SZKIC", citations=[Citation(source_file="wdwr02sli.pdf", slide_or_page="str. 14")])
    state = _state(
        2,
        review_notes="Za dużo szczegółów w kroku 2.",
        hint_draft=previous,
        session_history=[HistoryEntry(attempt="x", attempt_status="new_issue", help_level=1, hint="POPRZEDNIA WSKAZÓWKA")],
    )
    llm = _hint_llm()
    tutor_node(state, _cfg(llm, kb))  # type: ignore[arg-type]
    assert "Za dużo szczegółów w kroku 2." in llm.human_prompt
    assert "STARY SZKIC" in llm.human_prompt
    assert "POPRZEDNIA WSKAZÓWKA" in llm.human_prompt


def test_tutor_logs_propose_to_verifier(kb: Collection) -> None:
    out = tutor_node(_state(1), _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    last = out["acl_log"][-1]
    assert (last.performative, last.sender, last.receiver) == (Performative.PROPOSE, AgentName.TUTOR, AgentName.VERIFIER)


def test_llm_exception_is_wf10_failure(kb: Collection) -> None:
    out = tutor_node(_state(1), _cfg(FakeLLM(error=RuntimeError("503 Groq")), kb))  # type: ignore[arg-type]
    assert "503 Groq" in out["error"] and out["hint_draft"] is None
    assert out["acl_log"][-1].performative == Performative.FAILURE


def test_missing_diagnosis_is_failure(kb: Collection) -> None:
    state = _state(1)
    state.pop("diagnosis")
    out = tutor_node(state, _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    assert "diagnoz" in out["error"]


def test_forward_hint_informs_coordinator() -> None:
    hint = HintDraft(level=1, text="t", citations=[Citation(source_file="a.pdf", slide_or_page="1")])
    msg = forward_hint({"session_id": "s1", "approved_hint": hint})["acl_log"][0]  # type: ignore[typeddict-item]
    assert (msg.performative, msg.receiver) == (Performative.INFORM, AgentName.COORDINATOR)


def test_summary_wf9(kb: Collection) -> None:
    expected = SessionSummary(summary="Rozwiązano po jednej wskazówce.", key_concepts=["kryterium Savage'a"])
    llm = FakeLLM(summary=expected)
    state = _state(
        1,
        session_history=[HistoryEntry(attempt="x", attempt_status="new_issue", help_level=1, hint="WSKAZÓWKA_1")],
    )
    state["diagnosis"] = _diag().model_copy(update={"attempt_status": "solved"})
    out = summary_node(state, _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["summary"] == expected
    assert "WSKAZÓWKA_1" in llm.human_prompt
    assert SECRET_MARKER not in llm.human_prompt


def test_summary_failure_wf10(kb: Collection) -> None:
    out = summary_node(_state(1), _cfg(FakeLLM(error=RuntimeError("boom")), kb))  # type: ignore[arg-type]
    assert "boom" in out["error"] and "summary" not in out
