"""Turns text into vectors with a local model (FastEmbed), and counts tokens."""

import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import huggingface_hub.constants
import loguru
from fastembed import TextEmbedding
from tokenizers import Tokenizer

from research_assistant.errors import ModelUnavailable

logger = logging.getLogger(__name__)

# BGE models were trained to see this in front of a question, but not in front of a passage.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder:
    """One loaded embedding model. Loading takes a second or more, so make one per process
    and share it between threads; the caller owns it.

    The model is read from ``models_dir`` and downloaded only when it is not there yet.
    """

    def __init__(self, model_name: str, models_dir: Path) -> None:
        self.model_name = model_name
        self.models_dir = models_dir.expanduser()
        self._model = load_offline_first(TextEmbedding, model_name, self.models_dir)
        self.dimension: int = self._model.embedding_size
        # How many tokens (special tokens included) the model reads; the rest is cut off.
        truncation = self._model.model.tokenizer.truncation  # type: ignore[attr-defined]
        self.max_tokens: int = truncation["max_length"]
        # FastEmbed's own tokenizer cuts every text at 512 tokens, so it cannot say that a
        # text is too long. This copy counts all of it.
        counter = Tokenizer.from_str(self._model.model.tokenizer.to_str())  # type: ignore[attr-defined]
        counter.no_truncation()
        counter.no_padding()
        self._counter = counter

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Vectors for text to be searched. No instruction is added."""
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """The vector for a question, with BGE's query instruction in front."""
        return self.embed_passages([QUERY_INSTRUCTION + text])[0]

    def count_tokens(self, text: str) -> int:
        """How many tokens the model would see without its cut-off, special tokens included."""
        return len(self._counter.encode(text, add_special_tokens=True).ids)


def _silence_hugging_face() -> None:
    """No usage report to Hugging Face, and no Windows symlink warning in the output.

    huggingface_hub reads these two variables once, when it is first imported, and it may
    have been imported already (by FastEmbed, Docling or the program itself). So the values
    the library holds are set too.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY = True
    huggingface_hub.constants.HF_HUB_DISABLE_SYMLINKS_WARNING = True


_silence_hugging_face()


def load_offline_first[Model](
    kind: Callable[..., Model], model_name: str, models_dir: Path
) -> Model:
    """A FastEmbed model of the class ``kind`` from ``models_dir``, without a look at the network
    when its files are there; otherwise it is downloaded. Raises ``ModelUnavailable`` when it
    cannot be."""
    cache_dir = str(models_dir)
    try:
        return kind(model_name, cache_dir=cache_dir, local_files_only=True)
    except ValueError as error:
        # FastEmbed raises this when the model is missing, incomplete or has the wrong file
        # sizes. Any other error (a corrupt file, no permission) is not fixed by downloading.
        if not str(error).startswith("Could not load model"):
            raise
        logger.warning("Model %s is not complete in %s; downloading it", model_name, models_dir)
    with _errors_fastembed_logs() as logged:
        try:
            return kind(model_name, cache_dir=cache_dir)
        except Exception as error:  # no network, mostly; a full disk, a missing permission
            raise ModelUnavailable(model_name) from (logged[0] if logged else error)


@contextmanager
def _errors_fastembed_logs() -> Iterator[list[BaseException]]:
    """The errors FastEmbed logs in this thread while the block runs, first one first.

    It catches what stops a download (also a full disk or a missing permission), logs it and
    raises a ValueError that does not say what it was. Its log call runs inside the ``except``
    block, so the error can be taken from there, for our log to name its kind.
    """
    errors: list[BaseException] = []
    thread = threading.get_ident()

    def note(message: object) -> None:
        error = sys.exception()
        if error is not None:
            errors.append(error)

    sink = loguru.logger.add(
        note,
        level="ERROR",
        filter=lambda record: (
            record["thread"].id == thread and str(record["name"]).startswith("fastembed")
        ),
    )
    try:
        yield errors
    finally:
        loguru.logger.remove(sink)
