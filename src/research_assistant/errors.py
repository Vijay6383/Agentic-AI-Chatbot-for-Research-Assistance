class UserFacingError(Exception):
    """An error whose message is safe to show to the person using the app."""

    def __init__(
        self,
        message: str,
        status: int = 400,
        retry_after: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.retry_after = retry_after
        self.headers = headers


def unauthorized(message: str) -> UserFacingError:
    """A 401, which has to say what kind of sign-in is wanted."""
    return UserFacingError(message, status=401, headers={"WWW-Authenticate": "Bearer"})
