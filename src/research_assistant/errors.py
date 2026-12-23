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


class ModelUnavailable(UserFacingError):
    """A model is not on this computer and could not be downloaded."""

    def __init__(self, model_name: str) -> None:
        super().__init__(
            f"The model {model_name} is missing and could not be downloaded. It has to be "
            "downloaded once: connect this computer to the internet, then try again.",
            status=503,
        )


class ChatDeleted(UserFacingError):
    """The reply is gone, with its chat or the whole account, while it was worked on."""

    def __init__(self) -> None:
        super().__init__("This chat was deleted.", status=404)


class PermanentError(Exception):
    """Reading or processing a file failed, and trying again cannot help. Its text is shown to the
    person, so it must be safe to show: plain words that say what to do next."""


def unauthorized(message: str) -> UserFacingError:
    """A 401, which has to say what kind of sign-in is wanted."""
    return UserFacingError(message, status=401, headers={"WWW-Authenticate": "Bearer"})


def safe_reason(error: BaseException) -> str:
    """What went wrong in a few words that are safe to log: the kind of error and of its causes,
    never its text. The text of a library error can hold an address with a password, a key, an
    SQL value or a piece of a document."""
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(names) < 4:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return " caused by ".join(names)


def file_too_big(max_mb: int) -> UserFacingError:
    """The one place that words the size limit. A new exception each time, so none is kept alive
    with its traceback."""
    return UserFacingError(f"This file is larger than the {max_mb} MB limit.", status=413)
