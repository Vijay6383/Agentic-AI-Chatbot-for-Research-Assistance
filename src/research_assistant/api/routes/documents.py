from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from research_assistant.api.deps import CurrentUser, DocumentServiceDep
from research_assistant.api.schemas import DocumentOut
from research_assistant.api.upload import read_upload
from research_assistant.config import get_settings

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut)
async def upload_document(
    request: Request,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DocumentOut:
    """Add a file (form field "file"). The same file again gives back the first document."""
    declared = request.headers.get("content-length", "")
    filename, data = await read_upload(
        request.stream(),
        request.headers.get("content-type", ""),
        max_mb=get_settings().max_file_mb,
        declared_length=int(declared) if declared.isdigit() else None,
    )
    document = await run_in_threadpool(service.create, user.id, filename, data)
    return DocumentOut.model_validate(document)


@router.get("", response_model=list[DocumentOut])
def list_documents(
    user: CurrentUser,
    service: DocumentServiceDep,
) -> list[DocumentOut]:
    return [DocumentOut.model_validate(d) for d in service.list(user.id)]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: UUID,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DocumentOut:
    return DocumentOut.model_validate(service.get(user.id, document_id))
