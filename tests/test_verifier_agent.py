"""Testy VerifierAgent (WF-6, WF-7, WF-10)."""

from pathlib import Path
from typing import Any

import pytest
from chromadb.api.models.Collection import Collection
from langchain_core.messages import BaseMessage

from src.agents.verifier import route_verification, verifier_node
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.fipa_acl import Performative
from src.schemas.outputs import Citation, DiagnosisResult, HintDraft, VerificationResult
from src.schemas.state import GraphState

SECRET_MARKER = "TAJNY_WZORZEC_VERIFIER"
TASK = "Z1. Wybierz opcję A1..A4 wg kryterium minimalizacji maksymalnego żalu."
GOOD_CITATION = Citation(source_file="wdwr02sli.pdf", slide_or_page="str. 14")


class FakeLLM:
    def __init__(self, result: VerificationResult | None = None, error: Exception | None = None) -> None:
        self.result, self.error = result, error
        self.prompts: list[list[BaseMessage]] = []

    def with_structured_output(self, schema: type[Any]) -> "FakeLLM":
        assert schema is VerificationResult
        return self

    def invoke(self, messages: list[BaseMessage], **_: Any) -> VerificationResult:
        self.prompts.append(messages)
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result

    @property
    def human_prompt(self) -> str:
        return str(self.prompts[-1][-1].content)


APPROVE = VerificationResult(approved=True, reveals_solution=False, consistent_with_materials=True)
REJECT_LEAK = VerificationResult(approved=False, reveals_solution=True, consistent_with_materials=True, review_notes="Zdradza wynik.")


@pytest.fixture()
def kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(chroma_dir=tmp_path / "chroma_verifier", collection_name="verifier_tests")
    col.upsert(
        ids=["m1", "ref1", "ref_pending"],
        documents=[
            "Kryterium Savage'a: żal to różnica między najlepszym wynikiem w kolumnie a wynikiem decyzji.",
            f"{SECRET_MARKER}: maksymalne żale A1=400, A2=160, A3=320. Wynik: A2.",
            "NIEZATWIERDZONY wzorzec 999",
        ],
        metadatas=[
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 14", "doc_type": "material", "status": "approved"},
            {"source_file": "wdwr_zad.pdf", "slide_or_page": "str. 1", "doc_type": "reference_solution", "status": "approved", "task_id": "wdwr_zad:Z1"},
            {"source_file": "x.pdf", "slide_or_page": "1", "doc_type": "reference_solution", "status": "pending", "task_id": "wdwr_zad:Z1"},
        ],
    )
    return col


def _state(text: str = "Zastanów się, względem czego liczy się żal.", citation: Citation = GOOD_CITATION, **extra: Any) -> GraphState:
    state: GraphState = {
        "session_id": "s1",
        "task": TASK,
        "attempt": "A2",
        "help_level": 1,
        "hint_draft": HintDraft(level=1, text=text, citations=[citation]),
        "diagnosis": DiagnosisResult(task_match="same", matched_task_id="wdwr_zad:Z1", attempt_status="new_issue"),
        "rejection_count": 1,
    }
    state.update(extra)  # type: ignore[typeddict-item]
    return state


def _cfg(llm: FakeLLM, kb: Collection) -> dict[str, Any]:
    return {"configurable": {"llm": llm, "collection": kb}}


def _perfs(out: dict[str, Any]) -> list[Performative]:
    return [m.performative for m in out["acl_log"]]


def test_approve_returns_hint_and_accept_proposal(kb: Collection) -> None:
    state = _state()
    out = verifier_node(state, _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert out["approved_hint"] == state["hint_draft"] and out["review_notes"] is None
    assert Performative.ACCEPT_PROPOSAL in _perfs(out) and Performative.REJECT_PROPOSAL not in _perfs(out)


def test_reject_returns_notes_and_reject_proposal(kb: Collection) -> None:
    out = verifier_node(_state(), _cfg(FakeLLM(REJECT_LEAK), kb))  # type: ignore[arg-type]
    assert out["approved_hint"] is None and out["review_notes"] == "Zdradza wynik."
    assert Performative.REJECT_PROPOSAL in _perfs(out)


def test_verifier_only_assesses_does_not_count_rejections(kb: Collection) -> None:
    out = verifier_node(_state(), _cfg(FakeLLM(REJECT_LEAK), kb))  # type: ignore[arg-type]
    assert "rejection_count" not in out  # licznik prowadzi Koordynator


def test_verifier_sees_approved_reference_but_not_pending(kb: Collection) -> None:
    llm = FakeLLM(APPROVE)
    verifier_node(_state(), _cfg(llm, kb))  # type: ignore[arg-type]
    assert SECRET_MARKER in llm.human_prompt
    assert "NIEZATWIERDZONY" not in llm.human_prompt


def test_reference_not_leaked_to_state_or_notes(kb: Collection) -> None:
    out = verifier_node(_state(), _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert SECRET_MARKER not in repr(out)


def test_numbers_from_reference_force_rejection(kb: Collection) -> None:
    out = verifier_node(_state("Maksymalny żal dla A2 wynosi 160."), _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert out["approved_hint"] is None
    assert "liczbowe" in out["review_notes"]
    assert Performative.REJECT_PROPOSAL in _perfs(out)


def test_numbers_present_in_task_are_not_a_leak(kb: Collection) -> None:
    state = _state("Zadanie dotyczy opcji A1..A4, policz najpierw 400 jako start.", task="Z1. Tabela, a w niej wartość 400.")
    out = verifier_node(state, _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert out["approved_hint"] is not None


def test_nonexistent_citation_forces_rejection(kb: Collection) -> None:
    state = _state(citation=Citation(source_file="zmyslone.pdf", slide_or_page="str. 1"))
    out = verifier_node(state, _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert out["approved_hint"] is None and "nie istnieje" in out["review_notes"]


def test_no_reference_still_verifies_against_materials(kb: Collection) -> None:
    state = _state()
    state["diagnosis"] = DiagnosisResult(task_match="none", attempt_status="new_issue")
    llm = FakeLLM(APPROVE)
    out = verifier_node(state, _cfg(llm, kb))  # type: ignore[arg-type]
    assert out["approved_hint"] is not None and SECRET_MARKER not in llm.human_prompt


def test_llm_exception_is_wf10_failure(kb: Collection) -> None:
    out = verifier_node(_state(), _cfg(FakeLLM(error=RuntimeError("429 rate limit")), kb))  # type: ignore[arg-type]
    assert "429" in out["error"] and out["approved_hint"] is None
    assert out["acl_log"][-1].performative == Performative.FAILURE


def test_missing_draft_is_failure(kb: Collection) -> None:
    state = _state()
    state["hint_draft"] = None
    out = verifier_node(state, _cfg(FakeLLM(APPROVE), kb))  # type: ignore[arg-type]
    assert "szkicu" in out["error"]


def test_route_verification() -> None:
    hint = HintDraft(level=1, text="t", citations=[GOOD_CITATION])
    assert route_verification({"approved_hint": hint}) == "approved"  # type: ignore[typeddict-item]
    assert route_verification({"approved_hint": None}) == "rejected"  # type: ignore[typeddict-item]
    assert route_verification({"error": "x"}) == "error"  # type: ignore[typeddict-item]
