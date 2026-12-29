"""Testy jednostkowe TutorAgent."""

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
    """Mock LLM zapisujący prompty."""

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
    assert SECRET_MARKER not in llm.human_prompt  # Doradca nie widzi wzorca
    assert out["error"] is None


def test_citations_come_from_metadata_not_llm_text(kb: Collection) -> None:
    llm = _hint_llm(ids=[1, 99])  # 99 nie istnieje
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
    assert not llm.prompts  # LLM nie był wywołany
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


def test_llm_exception_is_wf10_failure_without_raw_api_error(kb: Collection) -> None:
    out = tutor_node(_state(1), _cfg(FakeLLM(error=RuntimeError("503 Groq")), kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and "503 Groq" not in out["error"]
    last = out["acl_log"][-1]
    assert last.performative == Performative.FAILURE and "503 Groq" in last.content["technical_reason"]


def test_rate_limit_is_retried_then_mapped_to_polish_message(kb: Collection) -> None:
    class RateLimited(FakeLLM):
        calls = 0

        def invoke(self, messages: list[BaseMessage], **_: Any) -> Any:
            RateLimited.calls += 1
            raise RuntimeError("Error code: 429 - rate_limit_exceeded, tokens per minute (TPM): Limit 8000, https://console.groq.com/settings/billing")

    cfg = _cfg(RateLimited(), kb)
    cfg["configurable"]["llm_retry_backoff"] = 0
    out = tutor_node(_state(1), cfg)  # type: ignore[arg-type]
    assert RateLimited.calls == 3
    assert "limit" in out["error"] and "billing" not in out["error"] and "429" not in out["error"]


def test_supporting_quote_kept_and_latex_delimiters_normalized(kb: Collection) -> None:
    llm = FakeLLM(
        hint=_HintLLMOutput(
            supporting_quote="żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji",
            text="Policz \\(r_{ij}\\) zgodnie z definicją [1].",
            source_ids=[1],
        )
    )
    draft = tutor_node(_state(2), _cfg(llm, kb))["hint_draft"]  # type: ignore[arg-type]
    assert draft.text == "Policz $r_{ij}$ zgodnie z definicją."
    assert draft.supporting_quote and "kolumnie" in draft.supporting_quote


def test_insufficient_materials_exits_wf10_without_citation(kb: Collection) -> None:
    llm = FakeLLM(hint=_HintLLMOutput(materials_sufficient=False, missing_concepts=["optimum Pareto"]))
    out = tutor_node(_state(1), _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and "optimum Pareto" in out["error"]
    assert out["acl_log"][-1].content["action"] == "hint_failed_insufficient_materials"


def test_revision_reuses_cached_chunks_without_new_query(kb: Collection) -> None:
    first = tutor_node(_state(1), _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    state = _state(1, review_notes="Za dużo.", hint_draft=first["hint_draft"], hint_chunks=first["hint_chunks"])
    out = tutor_node(state, _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is not None
    assert not any(m.performative == Performative.QUERY_REF for m in out["acl_log"])


def test_revision_without_new_chunks_breaks_rejection_loop(kb: Collection) -> None:
    first = tutor_node(_state(1), _cfg(_hint_llm(), kb))  # type: ignore[arg-type]
    all_ids = [c["chunk_id"] for c in first["hint_chunks"]] + ["m1", "m2"]
    state = _state(1, review_notes="Źródło nie pasuje.", hint_draft=first["hint_draft"], hint_chunks=first["hint_chunks"], rejected_chunk_ids=all_ids)
    llm = _hint_llm()
    out = tutor_node(state, _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["hint_draft"] is None and out["acl_log"][-1].content["action"] == "hint_failed_no_new_materials"
    assert not llm.prompts


def test_prompt_contains_universal_rules(kb: Collection) -> None:
    llm = _hint_llm()
    tutor_node(_state(1), _cfg(llm, kb))  # type: ignore[arg-type]
    system = str(llm.prompts[-1][0].content)
    for rule in ("supporting_quote", "materials_sufficient", "podpunktów", "gotowy wynik", "fragment 3", "$...$"):
        assert rule in system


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
        session_history=[HistoryEntry(attempt="x", attempt_status="new_issue", help_level=1, hint="WSKAZÓWKA_1: kryterium Savage'a")],
    )
    state["diagnosis"] = _diag().model_copy(update={"attempt_status": "solved"})
    out = summary_node(state, _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["summary"] == expected
    assert "WSKAZÓWKA_1" in llm.human_prompt
    assert SECRET_MARKER not in llm.human_prompt


def test_summary_failure_wf10(kb: Collection) -> None:
    out = summary_node(_state(1), _cfg(FakeLLM(error=RuntimeError("boom")), kb))  # type: ignore[arg-type]
    assert out["error"] and "boom" not in out["error"] and "summary" not in out
    assert "boom" in out["acl_log"][-1].content["technical_reason"]


def test_summary_filters_side_concepts_and_logs_query(kb: Collection) -> None:
    returned = SessionSummary(summary="Ok.", key_concepts=["minimalizacja maksymalnego żalu", "kryterium Hurwicza", "kryterium Savage'a"])
    out = summary_node(_state(1), _cfg(FakeLLM(summary=returned), kb))  # type: ignore[arg-type]
    assert out["summary"].key_concepts == ["minimalizacja maksymalnego żalu"]
    performatives = [m.performative for m in out["acl_log"]]
    assert Performative.QUERY_REF in performatives and performatives.count(Performative.INFORM) == 2
