import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_core.language_models import BaseChatModel
from qdrant_client import QdrantClient
from sqlalchemy import text
from starlette.datastructures import State

from research_assistant.agent.ask import no_model_message
from research_assistant.agent.llm import model_still_available
from research_assistant.api.database import UNUSABLE_MESSAGE, DatabaseSetup, is_connection_failure
from research_assistant.api.deps import ChatModel, Qdrant
from research_assistant.api.schemas import CheckOut, ReadyOut
from research_assistant.config import get_settings
from research_assistant.db.session import session_scope
from research_assistant.errors import safe_reason

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])


def _postgres(setup: DatabaseSetup) -> CheckOut:
    try:
        setup.ensure()
        with session_scope() as session:
            session.execute(text("SELECT 1"))
    except Exception as error:
        if is_connection_failure(error):
            setup.report_down(error)  # the container asks every few seconds: said once
            return CheckOut(ok=False, detail=UNUSABLE_MESSAGE)
        logger.warning("Health check: the database is not ready", exc_info=True)
        return CheckOut(ok=False, detail="The database could not be set up. See the log.")
    setup.report_up()
    return CheckOut(ok=True)


def _model(llm: BaseChatModel | None) -> CheckOut:
    settings = get_settings()
    # Ollama is asked every time: a model made earlier stays in memory after Ollama has stopped.
    if llm is not None and model_still_available(settings):
        return CheckOut(ok=True)
    return CheckOut(ok=False, detail=no_model_message(settings))


def _qdrant(client: QdrantClient, state: State) -> CheckOut:
    try:
        client.get_collections()
    except Exception as error:
        if not getattr(state, "qdrant_reported_down", False):  # said once, as for the database
            state.qdrant_reported_down = True
            logger.warning("Health check: Qdrant is not reachable (%s)", safe_reason(error))
        return CheckOut(ok=False, detail="Qdrant is not reachable.")
    if getattr(state, "qdrant_reported_down", False):
        state.qdrant_reported_down = False
        logger.warning("Health check: Qdrant is back")
    return CheckOut(ok=True)


@router.get("/live")
async def live() -> dict[str, bool]:
    """The program is running. It checks nothing, so it answers even when a service is down."""
    return {"live": True}


@router.get("/ready", response_model=ReadyOut)
def ready(request: Request, client: Qdrant, llm: ChatModel) -> JSONResponse:
    """Each dependency on its own. Ready means Postgres and Qdrant work; a missing model is
    reported but does not make the service unready, because uploads still work."""
    checks = {
        "postgres": _postgres(request.app.state.database),
        "qdrant": _qdrant(client, request.app.state),
        "model": _model(llm),
    }
    result = ReadyOut(
        ready=checks["postgres"].ok and checks["qdrant"].ok,
        checks=checks,
    )
    return JSONResponse(result.model_dump(), status_code=200 if result.ready else 503)
