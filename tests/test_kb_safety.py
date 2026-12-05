"""Testy bezpieczeństwa i izolacji dostępu do bazy wiedzy (WF-4, WF-11)."""

from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from src.knowledge_base.curator import get_chroma_collection
from src.knowledge_base.retriever import (
    get_reference_solution,
    match_task_in_bank,
    retrieve_knowledge,
)
from src.schemas.fipa_acl import AgentName


@pytest.fixture()
def kb_collection(tmp_path: Path) -> Collection:
    """Tworzy izolowaną kolekcję z materiałami approved i pending dla wszystkich doc_type."""
    col = get_chroma_collection(
        chroma_dir=tmp_path / "chroma_safety",
        collection_name="kb_safety_suite",
    )
    col.upsert(
        ids=[
            "mat:approved:1",
            "mat:pending:1",
            "task:approved:1",
            "task:pending:1",
            "ref:approved:1",
            "ref:pending:1",
        ],
        documents=[
            "Zatwierdzone notatki z wykładu: kryterium Walda i kryterium Hurwicza.",
            "Niezatwierdzony szkic notatek z wykładu pending.",
            "Z1. Zatwierdzone zadanie z banku dotyczące kryterium minimalizacji maksymalnego żalu.",
            "Z2. Niezatwierdzone zadanie oczekujące w pending.",
            "Wzorzec rozwiązania Z1: optymalna opcja to A4 przy maksymalnym żalu 280.",
            "Niezatwierdzony wzorzec rozwiązania Z1 w pending.",
        ],
        metadatas=[
            {
                "source_file": "wdwr02sli.pdf",
                "slide_or_page": "str. 10",
                "doc_type": "material",
                "status": "approved",
            },
            {
                "source_file": "szkic.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "material",
                "status": "pending",
            },
            {
                "source_file": "wdwr_zad.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
            {
                "source_file": "nowe_zad.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "pending",
                "task_id": "nowe_zad:Z2",
            },
            {
                "source_file": "wdwr_rozw.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "reference_solution",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
            {
                "source_file": "wdwr_rozw_draft.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "reference_solution",
                "status": "pending",
                "task_id": "wdwr_zad:Z1",
            },
        ],
    )
    return col


def test_wf4_tutor_blocked_from_reference_solution(kb_collection: Collection) -> None:
    """WF-4: TutorAgent otrzymuje PermissionError przy próbie pobrania reference_solution."""
    with pytest.raises(PermissionError, match="WF-4"):
        get_reference_solution(
            task_id="wdwr_zad:Z1",
            requester=AgentName.TUTOR,
            collection=kb_collection,
        )

    with pytest.raises(PermissionError, match="WF-4"):
        retrieve_knowledge(
            query="optymalna opcja A4",
            requester=AgentName.TUTOR,
            doc_types=["reference_solution"],
            collection=kb_collection,
        )


def test_wf4_tutor_default_search_excludes_reference_solutions(kb_collection: Collection) -> None:
    """WF-4: Domyślne zapytanie TutorAgent zwraca tylko 'material' i 'task', nigdy 'reference_solution'."""
    hits = retrieve_knowledge(
        query="kryterium żalu optymalna opcja A4",
        requester=AgentName.TUTOR,
        top_k=10,
        collection=kb_collection,
    )
    assert len(hits) >= 1
    assert all(h.doc_type in ("material", "task") for h in hits)
    assert all(h.status == "approved" for h in hits)


@pytest.mark.parametrize("agent", [AgentName.DIAGNOSIS, AgentName.VERIFIER])
def test_wf4_diagnosis_and_verifier_can_read_approved_reference_solution(
    kb_collection: Collection,
    agent: AgentName,
) -> None:
    """WF-4: Zarówno DiagnosisAgent, jak i VerifierAgent mogą pobrać zatwierdzony wzorzec."""
    refs = get_reference_solution(
        task_id="wdwr_zad:Z1",
        requester=agent,
        collection=kb_collection,
    )
    assert len(refs) == 1
    assert refs[0].doc_type == "reference_solution"
    assert refs[0].status == "approved"
    assert "A4" in refs[0].text


def test_wf11_pending_documents_never_returned_to_any_agent(kb_collection: Collection) -> None:
    """WF-11: Żaden agent nie otrzymuje dokumentów o statusie 'pending'."""
    for agent in (AgentName.DIAGNOSIS, AgentName.VERIFIER, AgentName.TUTOR):
        hits = retrieve_knowledge(
            query="niezatwierdzony szkic oczekujące pending",
            requester=agent,
            top_k=10,
            collection=kb_collection,
        )
        assert all(h.status == "approved" for h in hits)

    tasks = match_task_in_bank(
        task_query="niezatwierdzone zadanie oczekujące",
        requester=AgentName.DIAGNOSIS,
        top_k=10,
        collection=kb_collection,
    )
    assert all(t.status == "approved" for t in tasks)
    assert all(t.task_id != "nowe_zad:Z2" for t in tasks)
