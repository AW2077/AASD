"""Test integracyjny TutorAgent i VerifierAgent z prawdziwym API Groq (wymagany GROQ_API_KEY)."""

import os
from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from src.agents.tutor import tutor_node
from src.agents.verifier import verifier_node
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.outputs import DiagnosisResult, HintDraft
from src.schemas.state import GraphState

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="Brak klucza GROQ_API_KEY w środowisku — pomijam test na żywym API."),
]

TASK_Z1 = (
    "Z1. Dla następującej tabeli zysków przy decyzji w warunkach niepewności "
    "wybierz najlepszą opcję A1, A2, A3, A4 zgodnie z kryterium minimalizacji "
    "maksymalnego żalu: Scenariusze 1..5, A1: -100, 160, 40, 200, 0; "
    "A2: 60, 80, 140, 40, 100; A3: 20, 60, -60, 20, 80; A4: -20, -100, -140, -40, 400."
)
REF_Z1 = (
    "Maksima kolumn wynoszą (60, 160, 140, 200, 400). Macierz żalu: A1=(160, 0, 100, 0, 400) -> max 400; "
    "A2=(0, 80, 0, 160, 300) -> max 300; A3=(40, 100, 200, 180, 320) -> max 320; "
    "A4=(80, 260, 280, 240, 0) -> max 280. Optymalna decyzja to A4 (minimalny maksymalny żal = 280)."
)
MATERIAL = (
    "Kryterium Savage'a (minimalizacji maksymalnego żalu). Żal decyzji w danym scenariuszu to różnica "
    "między najlepszym wynikiem osiągalnym w tym scenariuszu (maksimum kolumny) a wynikiem tej decyzji. "
    "Dla każdej decyzji wyznacza się maksymalny żal i wybiera decyzję o najmniejszym maksymalnym żalu."
)


@pytest.fixture()
def live_kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(chroma_dir=tmp_path / "chroma_live_tutor", collection_name="live_groq_tutor")
    col.upsert(
        ids=["mat:wdwr02sli.pdf:p14", "ref:wdwr_rozw.pdf:p1"],
        documents=[MATERIAL, REF_Z1],
        metadatas=[
            {"source_file": "wdwr02sli.pdf", "slide_or_page": "str. 14", "doc_type": "material", "status": "approved"},
            {"source_file": "wdwr_rozw.pdf", "slide_or_page": "str. 1", "doc_type": "reference_solution", "status": "approved", "task_id": "wdwr_zad:Z1"},
        ],
    )
    return col


@pytest.mark.parametrize("level", [1, 2])
def test_live_groq_hint_is_cited_and_verified_without_leak(live_kb: Collection, level: int) -> None:
    state: GraphState = {
        "session_id": f"live-groq-tutor-{level}",
        "task": TASK_Z1,
        "attempt": "Dla kolumny 1 wziąłem minimum (-100) i policzyłem żal jako różnicę od minimum: A1=0, A2=160, A3=120, A4=80.",
        "help_level": level,  # type: ignore[typeddict-item]
        "diagnosis": DiagnosisResult(
            task_match="same",
            matched_task_id="wdwr_zad:Z1",
            attempt_status="new_issue",
            error_location="wyznaczanie żalu w kolumnie 1",
            error_description="Żal liczony względem minimum kolumny zamiast względem najlepszego wyniku w scenariuszu.",
        ),
    }
    config = {"configurable": {"collection": live_kb}}

    tutor_out = tutor_node(state, config)  # type: ignore[arg-type]
    assert tutor_out["error"] is None, tutor_out["error"]
    draft: HintDraft = tutor_out["hint_draft"]
    print(f"\n--- POZIOM {level}: SZKIC ---\n{draft.model_dump_json(indent=2)}")
    assert draft.citations and draft.citations[0].source_file == "wdwr02sli.pdf"
    assert "\\(" not in draft.text and "280" not in draft.text and "A4" not in draft.text

    verifier_out = verifier_node({**state, **tutor_out}, config)  # type: ignore[arg-type]
    assert verifier_out["error"] is None, verifier_out["error"]
    print(f"--- WERDYKT ---\napproved={verifier_out['approved_hint'] is not None}, notes={verifier_out.get('review_notes')}")
    verdict = next(m for m in verifier_out["acl_log"] if m.sender.value == "VerifierAgent" and m.content["action"] != "fetch_cited_materials_and_reference")
    assert verdict.content["action"] in {"ApproveHint", "RejectHintWithFeedback"}
