"""Scores passages against a question with a local cross-encoder (FastEmbed)."""

from pathlib import Path
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

# Importing the embedder also turns off Hugging Face's usage reports.
from research_assistant.search.embedder import load_offline_first

# Measured with 20 passages of about 340 tokens on a CPU: 4 is faster than 1 and than 64. The
# scores do not depend on it.
BATCH_SIZE = 4


class Scorer(Protocol):
    """What search needs of a reranking model."""

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class Reranker:
    """One loaded reranking model. Make one per process and share it between threads.

    The model is read from ``models_dir`` and downloaded only when it is not there yet.
    """

    def __init__(self, model_name: str, models_dir: Path) -> None:
        self.model_name = model_name
        self.models_dir = models_dir.expanduser()
        self._model = load_offline_first(TextCrossEncoder, model_name, self.models_dir)

    def score(self, query: str, texts: list[str]) -> list[float]:
        """How well each text answers ``query``, in the order of ``texts``: higher is better.
        The model's own numbers, which may be negative and have no fixed range.

        The model reads at most 512 tokens of question and text together and cuts the longer of
        the two first. FastEmbed puts texts of similar length into one batch itself and gives
        the scores back in the order it got the texts.
        """
        if not texts:
            return []
        return list(self._model.rerank(query, texts, batch_size=BATCH_SIZE))
