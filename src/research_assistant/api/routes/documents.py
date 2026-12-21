from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from research_assistant.api.deps import CurrentUser, DocumentServiceDep
from research_assistant.api.schemas import DeletingOut, DocumentOut
from research_assistant.api.upload import read_upload
from research_assistant.config import get_settings

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=202)
async def upload_document(
    request: Request,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DocumentOut:
    """Add a file (form field "file"). It is processed in the background: the answer says
    "queued", and the status changes as the worker goes on. The same file again gives back the
    first document (queued again, if it had failed)."""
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


@router.post("/{document_id}/retry", response_model=DocumentOut, status_code=202)
def retry_document(
    document_id: UUID,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DocumentOut:
    """Process a failed document again. Anything else is returned as it is."""
    return DocumentOut.model_validate(service.retry(user.id, document_id))


@router.delete("/{document_id}", response_model=DeletingOut, status_code=202)
def delete_document(
    document_id: UUID,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DeletingOut:
    """Hide the document now; its vectors, file and row are removed in the background."""
    service.delete(user.id, document_id)
    return DeletingOut(id=document_id)
