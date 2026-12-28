"""Retriever bazy wiedzy.

Zapewnia kontrolowany dostęp agentów do kolekcji ChromaDB:
- wymusza status 'approved' dla wszystkich zapytań,
- blokuje dostęp TutorAgent do dokumentów typu 'reference_solution' (WF-4),
- obsługuje izolację materiałów po `course_id`, próg `min_similarity`
  oraz wykluczanie odrzuconych fragmentów (`exclude_chunk_ids`),
- centralizuje pobieranie cytowanych chunków (`get_cited_chunks`) dla Weryfikatora.
"""

from chromadb.api.models.Collection import Collection
from pydantic import BaseModel, Field

from src.knowledge_base.curator import get_chroma_collection
from src.schemas.fipa_acl import AgentName
from src.schemas.outputs import Citation, DocType

_ROLE_ALLOWED_DOC_TYPES: dict[AgentName, tuple[DocType, ...]] = {
    AgentName.DIAGNOSIS: ("material", "task", "reference_solution"),
    AgentName.VERIFIER: ("material", "task", "reference_solution"),
    AgentName.TUTOR: ("material", "task"),
}


class RetrievedChunk(BaseModel):
    """Pojedynczy fragment zwrócony z bazy wiedzy wraz z metadanymi źródła."""

    chunk_id: str
    text: str
    source_file: str
    slide_or_page: str
    doc_type: DocType
    status: str
    task_id: str | None = None
    course_id: str | None = None
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)

    def to_citation(self) -> Citation:
        """Konwertuje metadane fragmentu na obiekt Citation zgodny ze schematem wyjść."""
        return Citation(
            source_file=self.source_file,
            slide_or_page=self.slide_or_page,
        )


def _normalize_course_id(course_id: str | None) -> str | None:
    if not course_id:
        return None
    cleaned = course_id.strip().lower()
    return cleaned or None


def _build_chunk(
    chunk_id: str,
    doc: str,
    meta: dict[str, object],
    similarity: float,
    default_doc_type: DocType | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(chunk_id),
        text=str(doc),
        source_file=str(meta.get("source_file", "")),
        slide_or_page=str(meta.get("slide_or_page", "")),
        doc_type=default_doc_type or meta["doc_type"],  # type: ignore[arg-type]
        status=str(meta.get("status", "")),
        task_id=str(meta["task_id"]) if meta.get("task_id") else None,
        course_id=str(meta["course_id"]) if meta.get("course_id") else None,
        similarity=similarity,
    )


def _resolve_allowed_doc_types(
    requester: AgentName,
    requested_doc_types: list[DocType] | None = None,
) -> list[DocType]:
    """Weryfikuje uprawnienia agenta i zwraca dozwoloną listę typów dokumentów."""
    if requester not in _ROLE_ALLOWED_DOC_TYPES:
        raise PermissionError(f"Agent {requester.value} nie ma uprawnień do odpytywania bazy wiedzy.")

    allowed = set(_ROLE_ALLOWED_DOC_TYPES[requester])
    if requested_doc_types is None:
        return list(_ROLE_ALLOWED_DOC_TYPES[requester])

    forbidden = set(requested_doc_types) - allowed
    if forbidden:
        raise PermissionError(f"Agent {requester.value} nie ma dostępu do typów dokumentów: {sorted(forbidden)} (blokada WF-4).")

    return [dt for dt in requested_doc_types if dt in allowed]


def retrieve_knowledge(
    query: str,
    requester: AgentName,
    top_k: int = 5,
    doc_types: list[DocType] | None = None,
    task_id: str | None = None,
    course_id: str | None = None,
    min_similarity: float = 0.0,
    exclude_chunk_ids: set[str] | list[str] | None = None,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Wyszukuje zatwierdzone fragmenty w ChromaDB z uwzględnieniem uprawnień agenta."""
    allowed_types = _resolve_allowed_doc_types(requester, doc_types)
    if not allowed_types or not query.strip() or top_k <= 0:
        return []

    target_collection = collection or get_chroma_collection()
    total_count = target_collection.count()
    if total_count == 0:
        return []

    conditions: list[dict[str, object]] = [
        {"status": "approved"},
        {"doc_type": {"$in": allowed_types}},
    ]
    if task_id:
        conditions.append({"task_id": task_id})
    normalized_course = _normalize_course_id(course_id)
    if normalized_course:
        conditions.append({"course_id": normalized_course})

    excluded = set(exclude_chunk_ids or ())
    fetch_count = min(top_k + len(excluded), total_count)

    results = target_collection.query(
        query_texts=[" ".join(query.split())],
        n_results=fetch_count,
        where={"$and": conditions},
        include=["metadatas", "documents", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    chunks: list[RetrievedChunk] = []
    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=False):
        cid = str(chunk_id)
        if cid in excluded:
            continue
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        if similarity < min_similarity:
            continue
        chunks.append(_build_chunk(cid, str(doc), meta or {}, similarity))
        if len(chunks) >= top_k:
            break
    return chunks


def match_task_in_bank(
    task_query: str,
    requester: AgentName = AgentName.DIAGNOSIS,
    top_k: int = 3,
    course_id: str | None = None,
    min_similarity: float = 0.0,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Wyszukuje pasujące zadania z zatwierdzonego banku zadań."""
    return retrieve_knowledge(
        query=task_query,
        requester=requester,
        top_k=top_k,
        doc_types=["task"],
        course_id=course_id,
        min_similarity=min_similarity,
        collection=collection,
    )


def has_reference_solution(
    task_id: str,
    requester: AgentName = AgentName.TUTOR,
    collection: Collection | None = None,
) -> bool:
    """Sprawdza wyłącznie istnienie zatwierdzonego wzorca bez zwracania jego treści (WF-4)."""
    if requester not in _ROLE_ALLOWED_DOC_TYPES:
        raise PermissionError(f"Agent {requester.value} nie ma uprawnień do odpytywania bazy wiedzy.")
    if not task_id.strip():
        return False

    target_collection = collection or get_chroma_collection()
    if target_collection.count() == 0:
        return False

    raw = target_collection.get(
        where={
            "$and": [
                {"status": "approved"},
                {"doc_type": "reference_solution"},
                {"task_id": task_id},
            ]
        },
        include=[],
    )
    return bool(raw.get("ids"))


def get_reference_solution(
    task_id: str,
    requester: AgentName,
    course_id: str | None = None,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Pobiera zatwierdzone rozwiązanie wzorcowe dla wskazanego task_id (Diagnosta i Weryfikator)."""
    _resolve_allowed_doc_types(requester, ["reference_solution"])
    if not task_id.strip():
        return []

    target_collection = collection or get_chroma_collection()
    if target_collection.count() == 0:
        return []

    conditions: list[dict[str, object]] = [
        {"status": "approved"},
        {"doc_type": "reference_solution"},
        {"task_id": task_id},
    ]
    normalized_course = _normalize_course_id(course_id)
    if normalized_course:
        conditions.append({"course_id": normalized_course})

    raw = target_collection.get(
        where={"$and": conditions},
        include=["metadatas", "documents"],
    )

    ids = raw.get("ids") or []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    return [
        _build_chunk(str(chunk_id), str(doc), meta or {}, 1.0, default_doc_type="reference_solution")
        for chunk_id, doc, meta in zip(ids, documents, metadatas, strict=False)
    ]


def get_cited_chunks(
    citations: list[Citation],
    requester: AgentName = AgentName.VERIFIER,
    course_id: str | None = None,
    collection: Collection | None = None,
) -> tuple[list[RetrievedChunk], list[Citation]]:
    """Pobiera zatwierdzone fragmenty materiałów dla listy cytatów i zwraca `(znalezione, brakujące)`."""
    _resolve_allowed_doc_types(requester, ["material"])
    if not citations:
        return [], []

    target_collection = collection or get_chroma_collection()
    if target_collection.count() == 0:
        return [], list(citations)

    normalized_course = _normalize_course_id(course_id)
    found: list[RetrievedChunk] = []
    missing: list[Citation] = []

    for citation in citations:
        conditions: list[dict[str, object]] = [
            {"status": "approved"},
            {"doc_type": "material"},
            {"source_file": citation.source_file},
            {"slide_or_page": citation.slide_or_page},
        ]
        if normalized_course:
            conditions.append({"course_id": normalized_course})

        raw = target_collection.get(
            where={"$and": conditions},
            include=["metadatas", "documents"],
        )
        ids = raw.get("ids") or []
        if not ids:
            missing.append(citation)
            continue

        for chunk_id, doc, meta in zip(ids, raw.get("documents") or [], raw.get("metadatas") or [], strict=False):
            found.append(_build_chunk(str(chunk_id), str(doc), meta or {}, 1.0, default_doc_type="material"))

    return found, missing
