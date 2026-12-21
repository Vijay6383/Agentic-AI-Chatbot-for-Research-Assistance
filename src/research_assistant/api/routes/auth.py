import anyio
from anyio import to_thread
from fastapi import APIRouter
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from research_assistant.api.schemas import LoginIn, RegisterIn, TokenOut
from research_assistant.auth.passwords import dummy_hash, hash_password, verify_password
from research_assistant.auth.tokens import issue_token
from research_assistant.db.models import User
from research_assistant.db.session import session_scope
from research_assistant.errors import UserFacingError, unauthorized

router = APIRouter(prefix="/auth", tags=["auth"])

# The slow part (hashing, and the database calls around it) runs in a thread, at most this many
# at a time. A request waiting for its turn waits on the event loop and holds no worker thread,
# so a crowd of sign-ins cannot keep the other routes from answering.
MAX_AT_ONCE = 4
_LIMITER = anyio.CapacityLimiter(MAX_AT_ONCE)

# Said the same way for a wrong password and for an email nobody registered.
SIGN_IN_FAILED = "The email or the password is not right."
# This tells anyone who asks that the address has an account. A local app with open
# registration accepts that; the alternative would be to send mail, which this app does not do.
EMAIL_TAKEN = "There is already an account with this email. Sign in instead."


@router.post("/register", response_model=TokenOut, status_code=201)
async def register(body: RegisterIn) -> TokenOut:
    """Make an account and sign in to it. The email is stored in lower case."""
    return await to_thread.run_sync(_register, body, limiter=_LIMITER)


def _register(body: RegisterIn) -> TokenOut:
    with session_scope() as session:
        if session.scalar(select(User.id).where(User.email == body.email)) is not None:
            raise UserFacingError(EMAIL_TAKEN, status=409)
    hashed = hash_password(body.password)  # slow: no database transaction is open meanwhile
    try:
        with session_scope() as session:
            user = User(email=body.email, password_hash=hashed)
            session.add(user)
            session.flush()  # the unique email decides when two registrations race
            user_id = user.id
    except IntegrityError:
        raise UserFacingError(EMAIL_TAKEN, status=409) from None
    return TokenOut(token=issue_token(user_id), email=body.email)


@router.post("/login", response_model=TokenOut)
async def login(body: LoginIn) -> TokenOut:
    return await to_thread.run_sync(_login, body, limiter=_LIMITER)


def _login(body: LoginIn) -> TokenOut:
    with session_scope() as session:
        user = session.scalar(select(User).where(User.email == body.email))
    # An unknown email is checked against a fixed hash, so it takes as long as a wrong password.
    stored = user.password_hash if user is not None else dummy_hash()
    matches = verify_password(body.password, stored)
    if user is None or not matches:
        raise unauthorized(SIGN_IN_FAILED)
    return TokenOut(token=issue_token(user.id), email=user.email)
