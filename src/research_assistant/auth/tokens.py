"""Sign-in tokens: HS256, valid for 60 minutes, carrying only the user's ID."""

import logging
import secrets
import threading
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt

from research_assistant.config import get_settings

logger = logging.getLogger(__name__)

ALGORITHM = "HS256"  # fixed when reading, so a token cannot choose how it is checked
LIFETIME = timedelta(minutes=60)
MIN_SECRET_LENGTH = 32


class InvalidToken(Exception):
    """The token is expired, altered, made for something else or not a token."""


class SecretTooShort(Exception):
    """``JWT_SECRET`` is set, but too short to be safe. The message is meant to be shown."""


_lock = threading.Lock()
_generated: str | None = None


def signing_secret() -> str:
    """``JWT_SECRET``, or a random one made once per run when it is not set (then every sign-in
    ends when the API restarts)."""
    global _generated
    configured = get_settings().jwt_secret
    if configured is not None:
        secret = configured.get_secret_value()
        if len(secret) < MIN_SECRET_LENGTH:
            raise SecretTooShort(
                f"JWT_SECRET is too short. Use at least {MIN_SECRET_LENGTH} characters, for "
                'example the output of: python -c "import secrets; '
                'print(secrets.token_urlsafe(48))"'
            )
        return secret
    with _lock:
        if _generated is None:
            _generated = secrets.token_urlsafe(48)
            logger.warning(
                "JWT_SECRET is not set, so a random one was made. All sign-ins end when the "
                "API restarts. Set JWT_SECRET in .env to keep them."
            )
        return _generated


def forget_generated_secret() -> None:
    """For tests."""
    global _generated
    with _lock:
        _generated = None


def issue_token(user_id: UUID, now: datetime | None = None) -> str:
    issued = now or datetime.now(UTC)
    claims = {"sub": str(user_id), "iat": issued, "exp": issued + LIFETIME}
    return jwt.encode(claims, signing_secret(), algorithm=ALGORITHM)


def read_token(token: str) -> UUID:
    """The user the token was issued for. Raises ``InvalidToken`` for anything else."""
    try:
        claims = jwt.decode(
            token,
            signing_secret(),
            algorithms=[ALGORITHM],
            options={"require": ["exp", "iat", "sub"]},
        )
        return UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError, KeyError):
        raise InvalidToken from None
