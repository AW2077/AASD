"""Testy kuratora bazy wiedzy na prawdziwych materiałach z kursu."""

import shutil
from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from src.knowledge_base.curator import (
    DOC_TYPE_TO_FOLDER,
    add_material,
    approve_material,
    extract_pdf_pages,
    find_similar_tasks,
    get_chroma_collection,
    list_materials,
    split_tasks,
    withdraw_material,
)
from src.knowledge_base.retriever import retrieve_knowledge
from src.schemas.fipa_acl import AgentName


def _find_pdf(filename: str, search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        for match in sorted(root.rglob(filename)):
            if "solutions" not in match.parts:
                return match
    return None


@pytest.fixture()
def search_roots() -> list[Path]:
    """Katalogi, w których mogą znajdować się prawdziwe pliki z kursu."""
    repo_root = Path(__file__).resolve().parents[1]
    return [
        repo_root / "data" / "materials",
        repo_root / "data",
        repo_root,
    ]


@pytest.fixture()
def isolated_kb(tmp_path: Path) -> tuple[Path, Collection]:
    """Tworzy odizolowane foldery materiałów oraz bazę ChromaDB dla testu."""
    materials_dir = tmp_path / "materials"
    collection = get_chroma_collection(
        chroma_dir=tmp_path / "chroma_db",
        collection_name="real_materials_check",
    )
    return materials_dir, collection


def test_split_tasks_on_wdwr_zad_and_kol1(search_roots: list[Path]) -> None:
    """Sprawdza podział na zadania i task_id dla wdwr_zad.pdf oraz wdwr_kol1.pdf."""
    zad_path = _find_pdf("wdwr_zad.pdf", search_roots)
    kol1_path = _find_pdf("wdwr_kol1.pdf", search_roots)

    if zad_path is None and kol1_path is None:
        pytest.skip("Brak plików wdwr_zad.pdf oraz wdwr_kol1.pdf na dysku.")

    extracted_by_file: dict[str, list[tuple[str, str]]] = {}

    for pdf_path in [p for p in (zad_path, kol1_path) if p is not None]:
        pages = extract_pdf_pages(pdf_path)
        assert len(pages) >= 1, f"Brak wyekstrahowanego tekstu z {pdf_path.name}"

        file_tasks: list[tuple[str, str]] = []
        last_task_id: str | None = None
        for _, page_text in pages:
            segments = split_tasks(page_text, pdf_path.stem, default_task_id=last_task_id)
            if segments:
                last_task_id = segments[-1][0]
            file_tasks.extend(segments)

        extracted_by_file[pdf_path.name] = file_tasks
        task_ids = [tid for tid, _ in file_tasks]

        assert len(task_ids) >= 1
        assert all(
            tid.endswith(tuple(f":Z{i}" for i in range(1, 20))) or ":ZAD_" in tid for tid in task_ids
        ), f"Nieoczekiwane task_id w {pdf_path.name}: {task_ids}"
        assert len(task_ids) == len(set(task_ids)), f"Zduplikowane task_id w {pdf_path.name}: {task_ids}"

        for tid, body in file_tasks:
            assert len(body.strip()) >= 20, f"Podejrzanie krótkie zadanie {tid} w {pdf_path.name}"

    if "wdwr_zad.pdf" in extracted_by_file:
        assert len(extracted_by_file["wdwr_zad.pdf"]) == 5, f"Oczekiwano 5 zadań w wdwr_zad.pdf, otrzymano: {[t[0] for t in extracted_by_file['wdwr_zad.pdf']]}"

    if "wdwr_kol1.pdf" in extracted_by_file:
        assert (
            len(extracted_by_file["wdwr_kol1.pdf"]) == 3
        ), f"Oczekiwano 3 zadań w wdwr_kol1.pdf, otrzymano: {[t[0] for t in extracted_by_file['wdwr_kol1.pdf']]}"


def test_find_similar_tasks_across_lists(
    isolated_kb: tuple[Path, Collection],
    search_roots: list[Path],
) -> None:
    """Weryfikuje, że zadania o tym samym schemacie i zmienionych danych są oznaczane jako 'variant'."""
    materials_dir, collection = isolated_kb
    zad_path = _find_pdf("wdwr_zad.pdf", search_roots)
    kol1_path = _find_pdf("wdwr_kol1.pdf", search_roots)
    kol2_path = _find_pdf("wdwr_kol2.pdf", search_roots)

    available_pdfs = [p for p in (zad_path, kol1_path, kol2_path) if p is not None]
    if len(available_pdfs) < 2:
        pytest.skip("Potrzeba co najmniej dwóch plików zadań (np. wdwr_zad.pdf i wdwr_kol1.pdf).")

    for pdf_path in available_pdfs:
        add_material(pdf_path, doc_type="task", materials_dir=materials_dir, collection=collection)
        approve_material(pdf_path.name, doc_type="task", materials_dir=materials_dir, collection=collection)

    all_matches: list[tuple[str, str, float, str]] = []
    for pdf_path in available_pdfs:
        last_task_id: str | None = None
        for _, page_text in extract_pdf_pages(pdf_path):
            segments = split_tasks(page_text, pdf_path.stem, default_task_id=last_task_id)
            if segments:
                last_task_id = segments[-1][0]
            for task_id, task_body in segments:
                matches = find_similar_tasks(
                    task_text=task_body,
                    doc_type="task",
                    collection=collection,
                    similarity_threshold=0.80,
                    duplicate_threshold=0.95,
                    exclude_source_file=pdf_path.name,
                )
                for m in matches:
                    assert m["relation"] in {"variant", "duplicate"}
                    all_matches.append(
                        (
                            task_id,
                            f"{m['task_id']} ({m['source_file']})",
                            float(m["similarity"]),
                            str(m["relation"]),
                        )
                    )

    assert len(all_matches) >= 2
    assert any(rel == "variant" for _, _, _, rel in all_matches)

    for src_id, dst_id, sim, rel in sorted(all_matches, key=lambda x: x[2], reverse=True):
        print(f"MATCH: {src_id} <-> {dst_id} | similarity={sim:.3f} | relation={rel}")


def test_pending_approved_withdraw_lifecycle_on_single_file(
    isolated_kb: tuple[Path, Collection],
    search_roots: list[Path],
    tmp_path: Path,
) -> None:
    """Sprawdza pełny cykl pending -> approved -> withdraw na jednym prawdziwym pliku."""
    materials_dir, collection = isolated_kb
    source_pdf = _find_pdf("wdwr_kol1.pdf", search_roots) or _find_pdf("wdwr_zad.pdf", search_roots) or _find_pdf("wdwr01sli.pdf", search_roots)
    if source_pdf is None:
        pytest.skip("Brak przykładowego pliku PDF na dysku do testu cyklu życia.")

    doc_type = "task" if "zad" in source_pdf.name or "kol" in source_pdf.name else "material"
    folder = DOC_TYPE_TO_FOLDER[doc_type]

    # Kopia do katalogu roboczego testu, żeby nie ruszać oryginalnego pliku źródłowego
    working_copy = tmp_path / "incoming" / source_pdf.name
    working_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_pdf, working_copy)

    # 1. Dodanie -> pending/ (niewidoczne dla retrievera)
    add_res = add_material(
        working_copy,
        doc_type=doc_type,  # type: ignore[arg-type]
        materials_dir=materials_dir,
        collection=collection,
    )
    assert add_res["chunks_indexed"] > 0
    assert (materials_dir / "pending" / folder / source_pdf.name).exists()
    assert not (materials_dir / "approved" / folder / source_pdf.name).exists()
    assert list_materials(materials_dir) == [
        {"filename": source_pdf.name, "doc_type": doc_type, "status": "pending", "course_id": None, "use_gemini_ocr": False}
    ]
    assert retrieve_knowledge("zadanie lub kryterium lub decyzja", requester=AgentName.TUTOR, collection=collection) == []

    # 2. Zatwierdzenie -> przeniesienie do approved/ i widoczność w retrieverze
    approved_path = approve_material(
        source_pdf.name,
        doc_type=doc_type,  # type: ignore[arg-type]
        materials_dir=materials_dir,
        collection=collection,
    )
    assert approved_path.exists()
    assert not (materials_dir / "pending" / folder / source_pdf.name).exists()
    assert list_materials(materials_dir) == [
        {"filename": source_pdf.name, "doc_type": doc_type, "status": "approved", "course_id": None, "use_gemini_ocr": False}
    ]
    approved_hits = retrieve_knowledge(
        "zadanie kryterium decyzja lub strategia",
        requester=AgentName.TUTOR,
        collection=collection,
    )
    assert len(approved_hits) > 0
    assert all(hit.status == "approved" for hit in approved_hits)

    # 3. Wycofanie -> powrót do pending/ i zniknięcie z wyników retrievera
    withdraw_material(
        source_pdf.name,
        doc_type=doc_type,  # type: ignore[arg-type]
        materials_dir=materials_dir,
        collection=collection,
        delete_file=False,
    )
    assert (materials_dir / "pending" / folder / source_pdf.name).exists()
    assert not (materials_dir / "approved" / folder / source_pdf.name).exists()
    assert list_materials(materials_dir) == [
        {"filename": source_pdf.name, "doc_type": doc_type, "status": "pending", "course_id": None, "use_gemini_ocr": False}
    ]
    assert retrieve_knowledge("zadanie kryterium decyzja lub strategia", requester=AgentName.TUTOR, collection=collection) == []
