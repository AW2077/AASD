"""Retriever bazy wiedzy.

Zapewnia kontrolowany dostęp agentów do kolekcji ChromaDB:
- wymusza status 'approved' dla wszystkich zapytań,
- blokuje dostęp TutorAgent do dokumentów typu 'reference_solution',
- udostępnia wyszukiwanie zadań w banku oraz pobieranie wzorców dla Diagnosty.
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
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)

    def to_citation(self) -> Citation:
        """Konwertuje metadane fragmentu na obiekt Citation zgodny ze schematem wyjść."""
        return Citation(
            source_file=self.source_file,
            slide_or_page=self.slide_or_page,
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
        raise PermissionError(f"Agent {requester.value} nie ma dostępu do typów dokumentów: {sorted(forbidden)} " "(blokada WF-4).")

    return [dt for dt in requested_doc_types if dt in allowed]


def retrieve_knowledge(
    query: str,
    requester: AgentName,
    top_k: int = 5,
    doc_types: list[DocType] | None = None,
    task_id: str | None = None,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Wyszukuje zatwierdzone fragmenty w ChromaDB z uwzględnieniem uprawnień agenta."""
    allowed_types = _resolve_allowed_doc_types(requester, doc_types)
    if not allowed_types or not query.strip():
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

    results = target_collection.query(
        query_texts=[" ".join(query.split())],
        n_results=min(top_k, total_count),
        where={"$and": conditions},
        include=["metadatas", "documents", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    chunks: list[RetrievedChunk] = []
    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=False):
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        chunks.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=str(doc),
                source_file=str(meta.get("source_file", "")),
                slide_or_page=str(meta.get("slide_or_page", "")),
                doc_type=meta["doc_type"],  # type: ignore[arg-type]
                status=str(meta.get("status", "")),
                task_id=str(meta["task_id"]) if meta.get("task_id") else None,
                similarity=similarity,
            )
        )
    return chunks


def match_task_in_bank(
    task_query: str,
    requester: AgentName = AgentName.DIAGNOSIS,
    top_k: int = 3,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Wyszukuje pasujące zadania z zatwierdzonego banku zadań."""
    return retrieve_knowledge(
        query=task_query,
        requester=requester,
        top_k=top_k,
        doc_types=["task"],
        collection=collection,
    )


def get_reference_solution(
    task_id: str,
    requester: AgentName,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Pobiera zatwierdzone rozwiązanie wzorcowe dla wskazanego task_id (tylko Diagnosta)."""
    _resolve_allowed_doc_types(requester, ["reference_solution"])
    if not task_id.strip():
        return []

    target_collection = collection or get_chroma_collection()
    if target_collection.count() == 0:
        return []

    raw = target_collection.get(
        where={
            "$and": [
                {"status": "approved"},
                {"doc_type": "reference_solution"},
                {"task_id": task_id},
            ]
        },
        include=["metadatas", "documents"],
    )

    ids = raw.get("ids") or []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    return [
        RetrievedChunk(
            chunk_id=str(chunk_id),
            text=str(doc),
            source_file=str(meta.get("source_file", "")),
            slide_or_page=str(meta.get("slide_or_page", "")),
            doc_type="reference_solution",
            status=str(meta.get("status", "")),
            task_id=str(meta["task_id"]) if meta.get("task_id") else None,
            similarity=1.0,
        )
        for chunk_id, doc, meta in zip(ids, documents, metadatas, strict=False)
    ]
