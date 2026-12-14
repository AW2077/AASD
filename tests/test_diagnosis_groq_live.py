"""Test integracyjny DiagnosisAgent z prawdziwym API Groq (uruchamiany gdy ustawiony GROQ_API_KEY)."""

import os
from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from src.agents.diagnosis import diagnosis_node
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.outputs import DiagnosisResult
from src.schemas.state import GraphState

pytestmark = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="Brak klucza GROQ_API_KEY w środowisku — pomijam test na żywym API.",
)

TASK_Z1 = (
    "Z1. Dla następującej tabeli zysków przy decyzji w warunkach niepewności "
    "wybierz najlepszą opcję A1, A2, A3, A4 zgodnie z kryterium minimalizacji "
    "maksymalnego żalu: Scenariusze 1..5, A1: -100, 160, 40, 200, 0; "
    "A2: 60, 80, 140, 40, 100; A3: 20, 60, -60, 20, 80; A4: -20, -100, -140, -40, 400."
)

REF_Z1 = (
    "Maksima kolumn wynoszą (60, 160, 140, 200, 400). "
    "Macierz żalu: A1=(160, 0, 100, 0, 400) -> max 400; "
    "A2=(0, 80, 0, 160, 300) -> max 300; "
    "A3=(40, 100, 200, 180, 320) -> max 320; "
    "A4=(80, 260, 280, 240, 0) -> max 280. "
    "Optymalna decyzja to A4 (minimalny maksymalny żal = 280)."
)


@pytest.fixture()
def live_kb(tmp_path: Path) -> Collection:
    col = get_chroma_collection(
        chroma_dir=tmp_path / "chroma_live_groq",
        collection_name="live_groq_diag",
    )
    col.upsert(
        ids=["task:wdwr_zad.pdf:p1:s0:c0", "ref:wdwr_rozw.pdf:p1:s0:c0"],
        documents=[TASK_Z1, REF_Z1],
        metadatas=[
            {
                "source_file": "wdwr_zad.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
            {
                "source_file": "wdwr_rozw.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "reference_solution",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
        ],
    )
    return col


def test_live_groq_diagnoses_wrong_regret_column_baseline(live_kb: Collection) -> None:
    """Sprawdza, czy model Groq poprawnie zwraca `DiagnosisResult` dla błędnej próby."""
    state: GraphState = {
        "session_id": "live-groq-1",
        "task": TASK_Z1,
        "attempt": ("Dla kolumny 1 wziąłem minimum (-100) i policzyłem żal jako różnicę od minimum: " "A1=0, A2=160, A3=120, A4=80."),
    }
    out = diagnosis_node(state, config={"configurable": {"collection": live_kb}})

    assert "error" not in out
    diag: DiagnosisResult = out["diagnosis"]
    print("\n--- ODPOWIEDŹ GROQ (DiagnosisResult) ---")
    print(diag.model_dump_json(indent=2))
    assert diag.task_match == "same"
    assert diag.matched_task_id == "wdwr_zad:Z1"
    assert diag.attempt_status == "new_issue"
    assert diag.error_location is not None
    assert diag.error_description is not None
