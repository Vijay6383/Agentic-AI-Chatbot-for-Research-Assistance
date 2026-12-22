from fastapi import APIRouter

from research_assistant.api.deps import CurrentUser, DocumentServiceDep, Searcher
from research_assistant.api.schemas import SearchIn, SearchOut

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchOut)
def search(
    body: SearchIn,
    user: CurrentUser,
    service: Searcher,
    documents: DocumentServiceDep,
) -> SearchOut:
    """Search only, without a language model: the passages with their place after each stage and
    their score."""
    documents.check_owned(user.id, body.document_ids or [])
    result = service.search(
        user.id, body.query, document_ids=body.document_ids, mode=body.mode, limit=body.limit
    )
    return SearchOut.model_validate(result)
