"""Kurator bazy wiedzy.

Obsługuje pełny cykl życia materiałów kursowych, zadań i rozwiązań wzorcowych:
- ekstrakcję tekstu (`pypdf` z czyszczeniem artefaktów LaTeX/PDF lub Gemini OCR),
- wykrywanie uszkodzonej warstwy tekstowej i opcjonalny automatyczny OCR,
- utrwalanie flagi `use_gemini_ocr` oraz `course_id` w pliku sidecar `.meta.json`
  (zatwierdzanie, wycofywanie i synchronizacja nie nadpisują już skanów OCR),
- podział na pojedyncze zadania i wykrywanie duplikatów/wariantów w ChromaDB.
"""

import base64
import hashlib
import json
import logging
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import chromadb
from chromadb.api.models.Collection import Collection
from pypdf import PdfReader

from src.config import CHROMA_DIR, GEMINI_OCR_MODEL
from src.schemas.outputs import DocType

logger = logging.getLogger(__name__)

ApprovalStatus = Literal["approved", "pending"]

COLLECTION_NAME = "course_knowledge_base"
DEFAULT_MATERIALS_DIR = Path("data/materials")

DOC_TYPE_TO_FOLDER: dict[DocType, str] = {
    "material": "notes",
    "task": "tasks",
    "reference_solution": "solutions",
}

_SLIDE_COUNTER_RE = re.compile(r"^\s*\d+\s*/\s*\d+\s*$")
_TASK_START_RE = re.compile(r"(?m)^(?:[Zz]adanie|[Zz]ad\.?|[Zz])[\s\-]*(?:\d+(?:[a-zA-Z])?)?(?:[\.\):]|\s*$|\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ0-9]))")
_TASK_ID_RE = re.compile(r"(?im)^(?:zadanie|zad\.?|z)[\s\-]*(\d+(?:[a-zA-Z])?)?(?:[\.\):]|\s*$|\s+)")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_SUBPOINT_RE = re.compile(r"(?m)(?:^|\s)\([a-z]\)")

_DETACHED_ACUTE_MAP = {
    "a": "á",
    "A": "Á",
    "c": "ć",
    "C": "Ć",
    "e": "é",
    "E": "É",
    "n": "ń",
    "N": "Ń",
    "o": "ó",
    "O": "Ó",
    "s": "ś",
    "S": "Ś",
    "z": "ź",
    "Z": "Ź",
}
_DETACHED_DOT_MAP = {"z": "ż", "Z": "Ż"}
_DETACHED_OGONEK_MAP = {"a": "ą", "A": "Ą", "e": "ę", "E": "Ę"}


def _normalize_course_id(course_id: str | None) -> str | None:
    if not course_id:
        return None
    cleaned = course_id.strip().lower()
    return cleaned or None


def _meta_path(pdf_path: Path) -> Path:
    """Ścieżka pliku sidecar z metadanymi (nie pasuje do globu `*.pdf`)."""
    return pdf_path.with_name(f"{pdf_path.name}.meta.json")


def _read_material_meta(pdf_path: Path) -> dict[str, Any]:
    """Odczytuje zapisane metadane materiału (`use_gemini_ocr`, `course_id`)."""
    meta_file = _meta_path(pdf_path)
    if not meta_file.exists():
        return {"use_gemini_ocr": False, "course_id": None}
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"use_gemini_ocr": False, "course_id": None}
        return {
            "use_gemini_ocr": bool(raw.get("use_gemini_ocr", False)),
            "course_id": _normalize_course_id(raw.get("course_id")),
        }
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Nie udało się odczytać metadanych %s: %s", meta_file, exc)
        return {"use_gemini_ocr": False, "course_id": None}


def _write_material_meta(
    pdf_path: Path,
    *,
    use_gemini_ocr: bool,
    course_id: str | None,
) -> None:
    """Zapisuje metadane materiału obok pliku PDF."""
    payload = {
        "use_gemini_ocr": bool(use_gemini_ocr),
        "course_id": _normalize_course_id(course_id),
    }
    _meta_path(pdf_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _move_material_meta(src_pdf: Path, dst_pdf: Path) -> None:
    src_meta = _meta_path(src_pdf)
    dst_meta = _meta_path(dst_pdf)
    if src_meta.exists():
        shutil.move(str(src_meta), str(dst_meta))


def _delete_material_meta(pdf_path: Path) -> None:
    meta_file = _meta_path(pdf_path)
    if meta_file.exists():
        meta_file.unlink()


def get_chroma_collection(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Collection:
    """Zwraca (lub tworzy) trwałą kolekcję ChromaDB z metryką cosinusową."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _normalize_whitespace(text: str) -> str:
    """Redukuje wielokrotne spacje i puste znaki do pojedynczych spacji."""
    return " ".join(text.split())


def _clean_pdf_text(text: str) -> str:
    """Czyści typowe artefakty ekstrakcji pypdf z plików LaTeX/PDF bez zgadywania symboli."""
    cleaned = text.replace("\xa0", " ").replace("\u00ad", "")
    cleaned = re.sub(
        r"´\s*([aAcCeEnNoOsSzZ])",
        lambda m: _DETACHED_ACUTE_MAP.get(m.group(1), m.group(0)),
        cleaned,
    )
    cleaned = re.sub(
        r"˙\s*([zZ])",
        lambda m: _DETACHED_DOT_MAP.get(m.group(1), m.group(0)),
        cleaned,
    )
    cleaned = re.sub(
        r"\s*↪\s*([aAeE])",
        lambda m: _DETACHED_OGONEK_MAP.get(m.group(1), m.group(0)),
        cleaned,
    )
    cleaned = unicodedata.normalize("NFC", cleaned)
    # Usuwamy znaki kontrolne (np. \x1f z symboli matematycznych), nie zgadując ich znaczenia
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)


def _looks_garbled_pdf(raw_pages: list[tuple[int, str]]) -> bool:
    """Wykrywa uszkodzoną warstwę tekstową PDF (wskazanie do użycia OCR)."""
    sample = "\n".join(text for _, text in raw_pages)
    if not sample.strip():
        return True
    bad_chars = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd↪´˙]", sample))
    return bad_chars >= 5 or (bad_chars / max(len(sample), 1)) > 0.005


def _strip_repeating_headers_footers(
    raw_pages: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Usuwa powtarzające się stopki/nagłówki oraz numery slajdów z wielostronicowych PDF."""
    if len(raw_pages) < 3:
        return raw_pages

    line_counts: Counter[str] = Counter()
    for _, text in raw_pages:
        unique_lines = {line.strip() for line in text.splitlines() if len(line.strip()) >= 4 and not _SLIDE_COUNTER_RE.match(line.strip())}
        line_counts.update(unique_lines)

    threshold = max(2, int(len(raw_pages) * 0.4))
    boilerplate = {line for line, count in line_counts.items() if count >= threshold}

    cleaned_pages: list[tuple[int, str]] = []
    for page_num, text in raw_pages:
        kept_lines = [line for line in text.splitlines() if line.strip() not in boilerplate and not _SLIDE_COUNTER_RE.match(line.strip())]
        cleaned_text = "\n".join(kept_lines).strip()
        if cleaned_text:
            cleaned_pages.append((page_num, cleaned_text))
    return cleaned_pages


def _deduplicate_beamer_frames(
    pages: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Odrzuca niepełne klatki animacji Beamer, zostawiając finalny stan slajdu."""
    if len(pages) < 2:
        return pages

    deduped: list[tuple[int, str]] = []
    for page_num, text in pages:
        norm_curr = _normalize_whitespace(text)
        if not norm_curr:
            continue

        if deduped:
            _, prev_text = deduped[-1]
            norm_prev = _normalize_whitespace(prev_text)
            if norm_prev == norm_curr or (len(norm_prev) < len(norm_curr) and norm_prev in norm_curr):
                deduped[-1] = (page_num, text)
                continue

        deduped.append((page_num, text))
    return deduped


def _extract_with_gemini_ocr(pdf_path: Path) -> list[tuple[int, str]]:
    """Transkrybuje PDF na czysty Markdown z tabelami i wzorami LaTeX przy użyciu Gemini."""
    from langchain_core.messages import HumanMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = GEMINI_OCR_MODEL or "gemini-3.5-flash-lite"
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)

    pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode("utf-8")
    prompt = (
        "Przepisz treść wszystkich stron załączonego pliku PDF na czysty Markdown. "
        "Tabele zapisz jako tabele Markdown (| ... |). "
        "Wzory matematyczne i relacje zapisz dokładnie w składni LaTeX ($...$, bez \\( \\)). "
        "Pomiń powtarzające się stopki i numery slajdów. "
        "Każdą stronę poprzedź znacznikiem '--- STRONA N ---'."
    )
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "media",
                "data": pdf_b64,
                "mime_type": "application/pdf",
            },
        ]
    )
    response = llm.invoke([message])
    content = response.content
    if isinstance(content, list):
        raw_output = "\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
    else:
        raw_output = str(content)

    parts = re.split(r"---\s*STRONA\s+(\d+)\s*---", raw_output)
    if len(parts) < 3:
        return [(1, raw_output.strip())] if raw_output.strip() else []

    pages: list[tuple[int, str]] = []
    for idx in range(1, len(parts) - 1, 2):
        page_num = int(parts[idx])
        page_text = parts[idx + 1].strip()
        if page_text:
            pages.append((page_num, page_text))
    return pages


def extract_pdf_pages(
    pdf_path: Path,
    use_gemini_ocr: bool = False,
    *,
    auto_ocr: bool = False,
) -> list[tuple[int, str]]:
    """Ekstrahuje tekst stron z PDF, czyści stopki i usuwa duplikaty klatek."""
    if use_gemini_ocr:
        return _extract_with_gemini_ocr(pdf_path)

    reader = PdfReader(str(pdf_path))
    raw_pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            raw_pages.append((page_num, text))

    if _looks_garbled_pdf(raw_pages):
        if auto_ocr:
            logger.warning("Wykryto uszkodzoną warstwę tekstową w %s — uruchamiam Gemini OCR.", pdf_path.name)
            return _extract_with_gemini_ocr(pdf_path)
        logger.warning(
            "Wykryto artefakty tekstowe w %s — dla wzorów/tabel rozważ indeksowanie z use_gemini_ocr=True.",
            pdf_path.name,
        )

    cleaned_raw = [(page_num, _clean_pdf_text(text)) for page_num, text in raw_pages]
    without_headers = _strip_repeating_headers_footers(cleaned_raw)
    return _deduplicate_beamer_frames(without_headers)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Dzieli tekst na nakładające się fragmenty bez ucinania w połowie słowa."""
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_tasks(
    page_text: str,
    base_stem: str,
    default_task_id: str | None = None,
) -> list[tuple[str, str]]:
    """Rozbija stronę na zadania po nagłówkach typu Z1, Z-1, Zadanie 1, Zad. 1 lub samo Zadanie."""
    matches = list(_TASK_START_RE.finditer(page_text))
    if not matches:
        cleaned = page_text.strip()
        if len(cleaned) < 120:
            return []
        return [(default_task_id or base_stem, cleaned)]

    tasks: list[tuple[str, str]] = []
    anon_counter = 0

    prefix_text = page_text[: matches[0].start()].strip()
    if default_task_id and len(prefix_text) >= 120:
        tasks.append((default_task_id, prefix_text))

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(page_text)
        block = page_text[start:end].strip()
        if not block:
            continue

        id_match = _TASK_ID_RE.match(block)
        raw_num = id_match.group(1).strip() if id_match and id_match.group(1) else ""

        if raw_num:
            task_id = f"{base_stem}:Z{raw_num.upper()}"
        else:
            anon_counter += 1
            task_id = f"{base_stem}:ZAD_{anon_counter}"

        tasks.append((task_id, block))

    return tasks


def _normalize_task_scheme_text(text: str) -> str:
    """Zamienia liczby na token <NUM>, aby łatwiej wykrywać ten sam schemat zadania."""
    normalized = _NUM_RE.sub("<NUM>", text.lower())
    return " ".join(normalized.split())


def _subpoint_signature(text: str) -> tuple[str, ...]:
    """Zwraca krotkę oznaczeń podpunktów, np. ('(a)', '(b)')."""
    return tuple(_SUBPOINT_RE.findall(text.lower()))


def find_similar_tasks(
    task_text: str,
    doc_type: str = "task",
    collection: Collection | None = None,
    similarity_threshold: float = 0.80,
    duplicate_threshold: float = 0.95,
    exclude_source_file: str | None = None,
    course_id: str | None = None,
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Zwraca pasujące zadania sklasyfikowane jako 'duplicate' lub 'variant'."""
    target_collection = collection or get_chroma_collection()
    if target_collection.count() == 0 or not task_text.strip():
        return []

    query_text = _normalize_task_scheme_text(task_text)
    clauses: list[dict[str, object]] = [{"doc_type": doc_type}]
    if exclude_source_file:
        clauses.append({"source_file": {"$ne": exclude_source_file}})
    normalized_course = _normalize_course_id(course_id)
    if normalized_course:
        clauses.append({"course_id": normalized_course})
    where_filter: dict[str, object] = clauses[0] if len(clauses) == 1 else {"$and": clauses}

    results = target_collection.query(
        query_texts=[query_text],
        n_results=min(top_k, target_collection.count()),
        where=where_filter,
        include=["metadatas", "documents", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    matches: list[dict[str, object]] = []
    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=False):
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        if similarity < similarity_threshold:
            continue

        has_same_subpoints = _subpoint_signature(task_text) == _subpoint_signature(str(doc))
        relation = "duplicate" if similarity >= duplicate_threshold and has_same_subpoints else "variant"
        matches.append(
            {
                "chunk_id": str(chunk_id),
                "task_id": meta.get("task_id"),
                "source_file": str(meta.get("source_file", "")),
                "slide_or_page": str(meta.get("slide_or_page", "")),
                "course_id": meta.get("course_id"),
                "similarity": similarity,
                "relation": relation,
                "preview": str(doc)[:200],
            }
        )

    return matches


def _delete_document_chunks(
    source_file: str,
    doc_type: DocType,
    collection: Collection,
) -> None:
    """Usuwa wszystkie istniejące fragmenty danego pliku z ChromaDB."""
    existing = collection.get(where={"$and": [{"source_file": source_file}, {"doc_type": doc_type}]})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def ingest_pdf(
    pdf_path: Path,
    doc_type: DocType,
    status: ApprovalStatus = "pending",
    task_id: str | None = None,
    course_id: str | None = None,
    collection: Collection | None = None,
    use_gemini_ocr: bool | None = None,
    *,
    auto_ocr: bool = False,
    pages: list[tuple[int, str]] | None = None,
) -> int:
    """Indeksuje plik PDF w ChromaDB z deduplikacją, podziałem na zadania i metadanymi kursu."""
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"Nie znaleziono pliku PDF: {pdf_path}")

    stored_meta = _read_material_meta(pdf_path)
    effective_ocr = bool(stored_meta["use_gemini_ocr"]) if use_gemini_ocr is None else bool(use_gemini_ocr)
    effective_course = _normalize_course_id(course_id) if course_id is not None else stored_meta["course_id"]

    target_collection = collection or get_chroma_collection()
    _delete_document_chunks(pdf_path.name, doc_type, target_collection)

    extracted_pages = pages if pages is not None else extract_pdf_pages(pdf_path, use_gemini_ocr=effective_ocr, auto_ocr=auto_ocr)
    seen_hashes: set[str] = set()

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []

    last_task_id: str | None = None
    for page_num, page_text in extracted_pages:
        if doc_type in ("task", "reference_solution") and not task_id:
            segments = split_tasks(
                page_text,
                pdf_path.stem,
                default_task_id=last_task_id,
            )
            if segments:
                last_task_id = segments[-1][0]
        else:
            segments = [(task_id or "", page_text)]

        for seg_idx, (seg_task_id, seg_text) in enumerate(segments):
            chunks = [_normalize_whitespace(seg_text)] if doc_type in ("task", "reference_solution") and len(seg_text) <= 1500 else chunk_text(seg_text)
            for chunk_idx, chunk in enumerate(chunks):
                chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                if chunk_hash in seen_hashes:
                    continue
                seen_hashes.add(chunk_hash)

                chunk_id = f"{doc_type}:{pdf_path.name}:p{page_num}:s{seg_idx}:c{chunk_idx}"
                meta: dict[str, str] = {
                    "source_file": pdf_path.name,
                    "slide_or_page": f"str. {page_num}",
                    "doc_type": doc_type,
                    "status": status,
                }
                if seg_task_id:
                    meta["task_id"] = seg_task_id
                if effective_course:
                    meta["course_id"] = effective_course

                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(meta)

    if ids:
        target_collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(ids)


def add_material(
    source_pdf: Path,
    doc_type: DocType,
    materials_dir: Path = DEFAULT_MATERIALS_DIR,
    collection: Collection | None = None,
    use_gemini_ocr: bool = False,
    course_id: str | None = None,
    *,
    auto_ocr: bool = False,
) -> dict[str, Any]:
    """Dodaje plik do pending/, zapisuje `.meta.json`, indeksuje (jednorazowa ekstrakcja) i wykrywa duplikaty."""
    target_collection = collection or get_chroma_collection()
    folder = DOC_TYPE_TO_FOLDER[doc_type]
    dest_dir = materials_dir / "pending" / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / source_pdf.name

    if source_pdf.resolve() != dest_path.resolve():
        shutil.copy2(source_pdf, dest_path)

    normalized_course = _normalize_course_id(course_id)
    pages = extract_pdf_pages(dest_path, use_gemini_ocr=use_gemini_ocr, auto_ocr=auto_ocr)
    ocr_recommended = (not use_gemini_ocr) and _looks_garbled_pdf(pages)

    _write_material_meta(
        dest_path,
        use_gemini_ocr=use_gemini_ocr or (auto_ocr and ocr_recommended),
        course_id=normalized_course,
    )

    similar_warnings: list[dict[str, Any]] = []
    if doc_type in ("task", "reference_solution"):
        last_task_id: str | None = None
        for _, page_text in pages:
            segments = split_tasks(page_text, dest_path.stem, default_task_id=last_task_id)
            if segments:
                last_task_id = segments[-1][0]
            for new_task_id, task_body in segments:
                matches = find_similar_tasks(
                    task_text=task_body,
                    doc_type=doc_type,
                    collection=target_collection,
                    exclude_source_file=dest_path.name,
                    course_id=normalized_course,
                )
                if matches:
                    similar_warnings.append({"new_task_id": new_task_id, "matches": matches})

    chunks_count = ingest_pdf(
        dest_path,
        doc_type=doc_type,
        status="pending",
        course_id=normalized_course,
        collection=target_collection,
        use_gemini_ocr=use_gemini_ocr,
        pages=pages,
    )
    return {
        "path": dest_path,
        "chunks_indexed": chunks_count,
        "similar_tasks": similar_warnings,
        "ocr_recommended": ocr_recommended,
        "course_id": normalized_course,
    }


def approve_material(
    filename: str,
    doc_type: DocType,
    materials_dir: Path = DEFAULT_MATERIALS_DIR,
    collection: Collection | None = None,
    use_gemini_ocr: bool | None = None,
    course_id: str | None = None,
) -> Path:
    """Zatwierdza materiał: przenosi plik i `.meta.json` do approved/, zachowując flagę OCR i `course_id`."""
    folder = DOC_TYPE_TO_FOLDER[doc_type]
    pending_path = materials_dir / "pending" / folder / filename
    approved_dir = materials_dir / "approved" / folder
    approved_dir.mkdir(parents=True, exist_ok=True)
    approved_path = approved_dir / filename

    if not pending_path.exists():
        raise FileNotFoundError(f"Brak pliku w pending: {pending_path}")

    stored_meta = _read_material_meta(pending_path)
    effective_ocr = bool(stored_meta["use_gemini_ocr"]) if use_gemini_ocr is None else bool(use_gemini_ocr)
    effective_course = _normalize_course_id(course_id) if course_id is not None else stored_meta["course_id"]

    shutil.move(str(pending_path), str(approved_path))
    _move_material_meta(pending_path, approved_path)
    _write_material_meta(approved_path, use_gemini_ocr=effective_ocr, course_id=effective_course)

    ingest_pdf(
        approved_path,
        doc_type=doc_type,
        status="approved",
        course_id=effective_course,
        collection=collection,
        use_gemini_ocr=effective_ocr,
    )
    return approved_path


def update_material(
    new_pdf: Path,
    doc_type: DocType,
    materials_dir: Path = DEFAULT_MATERIALS_DIR,
    collection: Collection | None = None,
    use_gemini_ocr: bool | None = None,
    course_id: str | None = None,
) -> Path:
    """Aktualizuje istniejący materiał, zachowując status oraz (jeśli nie podano) OCR i `course_id`."""
    folder = DOC_TYPE_TO_FOLDER[doc_type]
    approved_path = materials_dir / "approved" / folder / new_pdf.name
    pending_path = materials_dir / "pending" / folder / new_pdf.name

    if approved_path.exists():
        target_path, status = approved_path, "approved"
    elif pending_path.exists():
        target_path, status = pending_path, "pending"
    else:
        res = add_material(
            new_pdf,
            doc_type=doc_type,
            materials_dir=materials_dir,
            collection=collection,
            use_gemini_ocr=bool(use_gemini_ocr) if use_gemini_ocr is not None else False,
            course_id=course_id,
        )
        return Path(res["path"])

    stored_meta = _read_material_meta(target_path)
    effective_ocr = bool(stored_meta["use_gemini_ocr"]) if use_gemini_ocr is None else bool(use_gemini_ocr)
    effective_course = _normalize_course_id(course_id) if course_id is not None else stored_meta["course_id"]

    if new_pdf.resolve() != target_path.resolve():
        shutil.copy2(new_pdf, target_path)

    _write_material_meta(target_path, use_gemini_ocr=effective_ocr, course_id=effective_course)
    ingest_pdf(
        target_path,
        doc_type=doc_type,
        status=status,
        course_id=effective_course,
        collection=collection,
        use_gemini_ocr=effective_ocr,
    )
    return target_path


def withdraw_material(
    filename: str,
    doc_type: DocType,
    materials_dir: Path = DEFAULT_MATERIALS_DIR,
    collection: Collection | None = None,
    delete_file: bool = False,
) -> None:
    """Wycofuje materiał z obiegu (usuwa lub przenosi wraz z `.meta.json` do pending/)."""
    target_collection = collection or get_chroma_collection()
    _delete_document_chunks(filename, doc_type, target_collection)

    folder = DOC_TYPE_TO_FOLDER[doc_type]
    approved_path = materials_dir / "approved" / folder / filename
    pending_dir = materials_dir / "pending" / folder
    pending_dir.mkdir(parents=True, exist_ok=True)
    pending_path = pending_dir / filename

    if approved_path.exists():
        if delete_file:
            approved_path.unlink()
            _delete_material_meta(approved_path)
        else:
            stored_meta = _read_material_meta(approved_path)
            shutil.move(str(approved_path), str(pending_path))
            _move_material_meta(approved_path, pending_path)
            ingest_pdf(
                pending_path,
                doc_type=doc_type,
                status="pending",
                course_id=stored_meta["course_id"],
                collection=target_collection,
                use_gemini_ocr=stored_meta["use_gemini_ocr"],
            )
    elif delete_file and pending_path.exists():
        pending_path.unlink()
        _delete_material_meta(pending_path)


def list_materials(materials_dir: Path = DEFAULT_MATERIALS_DIR) -> list[dict[str, Any]]:
    """Zwraca listę wszystkich plików w bazie wraz z kategorią, statusem, `course_id` i flagą OCR."""
    items: list[dict[str, Any]] = []
    for status in ("approved", "pending"):
        for doc_type, folder in DOC_TYPE_TO_FOLDER.items():
            folder_path = materials_dir / status / folder
            if not folder_path.exists():
                continue
            for pdf_file in sorted(folder_path.glob("*.pdf")):
                meta = _read_material_meta(pdf_file)
                items.append(
                    {
                        "filename": pdf_file.name,
                        "doc_type": doc_type,
                        "status": status,
                        "course_id": meta["course_id"],
                        "use_gemini_ocr": meta["use_gemini_ocr"],
                    }
                )
    return items


def index_all_materials(
    materials_dir: Path = DEFAULT_MATERIALS_DIR,
    collection: Collection | None = None,
    course_id: str | None = None,
) -> dict[str, int]:
    """Synchronizuje foldery approved/ i pending/ z ChromaDB z zachowaniem flagi OCR z `.meta.json`."""
    target_collection = collection or get_chroma_collection()
    stats = {"approved": 0, "pending": 0}
    course_override = _normalize_course_id(course_id) if course_id is not None else None

    for status in ("approved", "pending"):
        for doc_type, folder in DOC_TYPE_TO_FOLDER.items():
            folder_path = materials_dir / status / folder
            if not folder_path.exists():
                continue
            for pdf_file in sorted(folder_path.glob("*.pdf")):
                meta = _read_material_meta(pdf_file)
                count = ingest_pdf(
                    pdf_path=pdf_file,
                    doc_type=doc_type,
                    status=status,
                    course_id=course_override if course_id is not None else meta["course_id"],
                    collection=target_collection,
                    use_gemini_ocr=meta["use_gemini_ocr"],
                )
                stats[status] += count

    return stats


if __name__ == "__main__":
    summary = index_all_materials()
    print(f"Zaindeksowano fragmenty: {summary}")
