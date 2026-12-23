"""The Qdrant index of chunks: search by meaning (vectors) and by keyword (BM25)."""

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any, Protocol
from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from research_assistant.chunking.model import Chunk
from research_assistant.config import get_settings
from research_assistant.errors import UserFacingError
from research_assistant.search.embedder import Embedder

logger = logging.getLogger(__name__)

# Never change this: every chunk ID is derived from it, so a new value orphans stored chunks.
_CHUNK_NAMESPACE = UUID("6f0e3c1a-52d4-4b7e-9a31-8c2d5e7f1b64")
_BATCH_SIZE = 64
_KEYWORD_VECTOR = "keyword_text"
# A collection that another program just created may not be ready yet, and Qdrant answers 5xx
# ("0 of 0 read operations failed"). Setting up the index tries again for this long.
RETRY_SECONDS = 5.0
RETRY_PAUSE = 0.2


def _retry_while_not_ready[T](call: Callable[[], T]) -> T:
    """Call again after a short pause while Qdrant answers with a 5xx; after ``RETRY_SECONDS``
    the last error is raised. Any other error is raised at once."""
    deadline = time.monotonic() + RETRY_SECONDS
    while True:
        try:
            return call()
        except UnexpectedResponse as error:
            if (error.status_code or 0) < 500 or time.monotonic() >= deadline:
                raise
            time.sleep(RETRY_PAUSE)


def chunk_id(document_id: UUID, chunker: str, ordinal: int) -> UUID:
    """The ID of one chunk, also its Qdrant point ID. The same input gives the same ID."""
    return uuid5(_CHUNK_NAMESPACE, f"{document_id}/{chunker}/{ordinal}")


REINDEX_NEEDED = (
    "The search index was made with another embedding model than the settings name, so it can't "
    "be searched. Run `research-assistant reindex`, then restart the app."
)


class ReindexNeeded(UserFacingError):
    """The searched collection holds vectors of another model: nothing can be searched in it or
    written to it until ``reindex`` has made a new one."""

    def __init__(self) -> None:
        super().__init__(REINDEX_NEEDED, status=503)


class IndexMismatchError(RuntimeError):
    """The collection on disk was made for other vectors than the embedder produces."""


class Passage(Protocol):
    """What ``indexed_text`` needs of a chunk: one just split, or its row in Postgres."""

    @property
    def section(self) -> str | None: ...

    @property
    def search_text(self) -> str: ...


def indexed_text(title: str, chunk: Passage) -> str:
    """What the searches and the reranking model read of a chunk: title, section and search text,
    each on its own line."""
    return "\n".join(part for part in (title, chunk.section, chunk.search_text) if part)


def embedding_text(embedder: Embedder, title: str, chunk: Chunk) -> str:
    """What is embedded: the same text as ``indexed_text``, unless the model could not read it all.

    The model reads a limited number of tokens and drops the rest from the end. When title,
    section and passage together are too long, the title and the section are cut to their
    first words (as many as fit); the passage is never cut.
    """
    full = indexed_text(title, chunk)
    if embedder.count_tokens(full) <= embedder.max_tokens:
        return full

    def with_words(count: int) -> str:
        short_title = " ".join(title.split()[:count])
        short_section = " ".join(chunk.section.split()[:count]) if chunk.section else None
        return indexed_text(short_title, replace(chunk, section=short_section))

    fits, too_long = 0, max(len(title.split()), len((chunk.section or "").split()))
    while too_long - fits > 1:  # the answer is between "fits" and "too_long"
        middle = (fits + too_long) // 2
        if embedder.count_tokens(with_words(middle)) <= embedder.max_tokens:
            fits = middle
        else:
            too_long = middle
    return with_words(fits)


class ChunkIndex:
    """Chunks of every user's documents in one Qdrant collection.

    ``collection`` is the one made by ``embedder`` and ``chunker``, and ``add`` writes to it.
    Searches go through the alias ``chunks-active``, which may point to another collection: after
    a change of the settings, until ``reindex`` moves it. ``active`` gives that one.
    ``prefix`` goes in front of every name so installations can share one Qdrant; it
    defaults to the ``QDRANT_PREFIX`` setting.
    """

    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        chunker: str,
        *,
        prefix: str | None = None,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self.chunker = chunker
        self._prefix = get_settings().qdrant_prefix if prefix is None else prefix
        self._model = embedder.model_name.split("/")[-1].replace(".", "-")
        self.collection = f"{self._prefix}chunks__{self._model}__{chunker}"
        self.alias = f"{self._prefix}chunks-active"

    def ensure(self) -> None:
        """Create what is missing: the collection, its payload indexes and the alias.

        Safe to call on every start, also by several programs at once. An existing
        collection made for other vectors raises ``IndexMismatchError``; payload indexes with
        other settings are logged and kept; an alias that already points to another
        collection is left alone. Only ``reindex`` moves the alias, and it builds only a
        collection that is not searched: a searched one has to be deleted first.
        """
        self._ensure_collection()
        self._ensure_alias()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self.collection):
            self._create_collection()
        info = _retry_while_not_ready(lambda: self._client.get_collection(self.collection))
        self._check_vectors(info.config.params.vectors)
        for field, wanted in self._payload_indexes().items():
            existing = info.payload_schema.get(field)
            if existing is None:
                self._create_payload_index(field, wanted)
            elif _index_settings(existing.params) != _index_settings(wanted):
                logger.warning(
                    "Payload index %s of %s has settings %s, expected %s; keeping it. "
                    "Results can differ. To build it again, %s",
                    field,
                    self.collection,
                    _index_settings(existing.params),
                    _index_settings(wanted),
                    self._how_to_build_again(),
                )

    def active_collection(self) -> str | None:
        """The collection that is searched, or None when there is no alias yet. Asked each time:
        ``reindex`` moves the alias while other programs run."""
        aliases = self._client.get_aliases().aliases
        return next((a.collection_name for a in aliases if a.alias_name == self.alias), None)

    def active(self) -> "ChunkIndex":
        """The index of the searched collection: new documents are split the way it was made
        (its ``chunker``) and written to it, so that a document that is ready is found. Raises
        ``ReindexNeeded`` when it was made with another model than this one's."""
        name = self.active_collection()
        if name is None or name == self.collection:
            return self
        made = name.removeprefix(f"{self._prefix}chunks__")
        model, _, chunker = made.rpartition("__")
        if model != self._model:
            raise ReindexNeeded
        return ChunkIndex(self._client, self._embedder, chunker, prefix=self._prefix)

    def renew(self) -> None:
        """Make this collection again, empty. Only ``reindex`` does, and only while another one
        is searched."""
        self._client.delete_collection(self.collection)  # does nothing when there is none
        self._ensure_collection()

    def switch(self) -> None:
        """Make this collection the searched one, in one step."""
        operations: list[models.AliasOperations] = []
        if self.active_collection() is not None:
            delete = models.DeleteAlias(alias_name=self.alias)
            operations.append(models.DeleteAliasOperation(delete_alias=delete))
        create = models.CreateAlias(collection_name=self.collection, alias_name=self.alias)
        operations.append(models.CreateAliasOperation(create_alias=create))
        self._client.update_collection_aliases(operations)

    def remove_other_collections(self) -> None:
        """Delete every chunks collection with this prefix except this one."""
        for name in list(self._chunks_collections()):
            if name != self.collection:
                self._client.delete_collection(name)

    def _create_collection(self) -> None:
        vectors = models.VectorParams(
            size=self._embedder.dimension, distance=models.Distance.COSINE
        )
        try:
            self._client.create_collection(self.collection, vectors_config=vectors)
        except UnexpectedResponse as error:
            if error.status_code != 409:  # 409: another program created it first
                raise

    def _create_payload_index(
        self, field: str, schema: models.KeywordIndexParams | models.TextIndexParams
    ) -> None:
        try:
            _retry_while_not_ready(
                lambda: self._client.create_payload_index(
                    self.collection, field, field_schema=schema
                )
            )
        except UnexpectedResponse as error:
            if error.status_code != 409:
                raise

    def _check_vectors(self, vectors: Any) -> None:
        if (
            not isinstance(vectors, models.VectorParams)
            or vectors.size != self._embedder.dimension
            or vectors.distance != models.Distance.COSINE
        ):
            raise IndexMismatchError(
                f"Collection {self.collection} was made for other vectors than "
                f"{self._embedder.model_name} produces ({self._embedder.dimension} numbers, "
                f"cosine distance): it has {vectors!r}. To build it again, "
                f"{self._how_to_build_again()}"
            )

    def _how_to_build_again(self) -> str:
        """``reindex`` leaves a searched collection as it is, so it has to go first. The app is
        stopped for it: at a start, or a request, it would make an empty one instead."""
        return (
            f"stop the API and the worker, delete the collection {self.collection} in Qdrant, "
            "run `research-assistant reindex`, and start them again"
        )

    @staticmethod
    def _payload_indexes() -> dict[str, models.KeywordIndexParams | models.TextIndexParams]:
        return {
            "user_id": models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD, is_tenant=True
            ),
            "document_id": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
            _KEYWORD_VECTOR: models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                stopwords=models.Language.ENGLISH,
                stemmer=models.SnowballParams(
                    type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
                ),
                scoring=True,
            ),
        }

    def _ensure_alias(self) -> None:
        if self.active_collection() is None:
            operation = models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=self.collection, alias_name=self.alias
                )
            )
            try:
                self._client.update_collection_aliases([operation])
            except UnexpectedResponse as error:
                if error.status_code != 409:
                    raise
        self._say_if_reindex_is_waiting()

    def _say_if_reindex_is_waiting(self) -> None:
        searched = self.active_collection()
        if searched == self.collection:
            return
        try:
            self.active()
            meanwhile = "searches and new uploads keep using the old one"
        except ReindexNeeded:
            meanwhile = "it was made with another embedding model, so nothing can be searched"
        logger.warning(
            "A reindex is waiting: the alias %s points to %s, and the settings ask for %s; "
            "%s. Run `research-assistant reindex`",
            self.alias,
            searched,
            self.collection,
            meanwhile,
        )

    def add(self, *, user_id: UUID, document_id: UUID, title: str, chunks: list[Chunk]) -> None:
        """Store the chunks of one document. Adding the same chunks again overwrites them."""
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [indexed_text(title, chunk) for chunk in batch]
            vectors = self._embedder.embed_passages(
                [embedding_text(self._embedder, title, chunk) for chunk in batch]
            )
            points = [
                models.PointStruct(
                    id=str(chunk_id(document_id, self.chunker, chunk.ordinal)),
                    vector=vector,
                    payload={
                        "user_id": str(user_id),
                        "document_id": str(document_id),
                        "keyword_text": text,
                    },
                )
                for chunk, vector, text in zip(batch, vectors, texts, strict=True)
            ]
            self._client.upsert(self.collection, points=points, wait=True)

    def remove_document(self, document_id: UUID) -> None:
        """Delete the document's chunks from every chunks collection with this prefix."""
        selector = models.FilterSelector(
            filter=models.Filter(must=[_document_condition([document_id])])
        )
        for name in self._chunks_collections():
            try:
                self._client.delete(name, points_selector=selector, wait=True)
            except UnexpectedResponse as error:
                if error.status_code != 404:  # 404: reindex removed the collection meanwhile
                    raise

    def count_tokens(self, text: str) -> int:
        """How many tokens the embedding model sees in ``text``."""
        return self._embedder.count_tokens(text)

    def embed_query(self, query: str) -> list[float]:
        """The vector of a question, for ``search``."""
        return self._embedder.embed_query(query)

    def search(
        self,
        user_id: UUID,
        *,
        vector: list[float] | None,
        words: str | None,
        limit: int,
        document_ids: list[UUID] | None,
    ) -> tuple[list[UUID], list[UUID]]:
        """Chunk IDs closest in meaning to ``vector``, and chunk IDs that contain ``words`` (word
        forms too), each list best first and at most ``limit`` long. A list is empty when what it
        is asked with is None. Both are asked in one request.

        Word frequencies are taken from this user's chunks only, so other users' files never
        change the order.
        """
        if document_ids is not None and not document_ids:
            return [], []
        if words is not None and not words.strip():
            words = None  # nothing to look for
        selected = _user_filter(user_id, document_ids)
        requests: list[models.QueryRequest] = []
        if vector is not None:
            self.active()  # a vector of this model means nothing in a collection of another
            requests.append(models.QueryRequest(query=vector, filter=selected, limit=limit))
        if words is not None:
            user_only = _user_filter(user_id, None)
            requests.append(
                models.QueryRequest(
                    query=models.TextQuery(text=words),
                    using=_KEYWORD_VECTOR,
                    filter=selected,
                    params=models.SearchParams(idf=models.IdfCorpusParams(corpus=user_only)),
                    limit=limit,
                )
            )
        if not requests:
            return [], []
        answers = iter(self._client.query_batch_points(self.alias, requests=requests))
        meant = _ordered(next(answers).points) if vector is not None else []
        worded = _ordered(next(answers).points) if words is not None else []
        return meant, worded

    def meaning(
        self, user_id: UUID, query: str, limit: int, document_ids: list[UUID] | None
    ) -> list[UUID]:
        """The meaning list of ``search`` alone."""
        vector = self.embed_query(query)
        return self.search(
            user_id, vector=vector, words=None, limit=limit, document_ids=document_ids
        )[0]

    def keyword(
        self, user_id: UUID, query: str, limit: int, document_ids: list[UUID] | None
    ) -> list[UUID]:
        """The keyword list of ``search`` alone."""
        return self.search(
            user_id, vector=None, words=query, limit=limit, document_ids=document_ids
        )[1]

    def _chunks_collections(self) -> Iterator[str]:
        for collection in self._client.get_collections().collections:
            if collection.name.startswith(f"{self._prefix}chunks__"):
                yield collection.name


def _index_settings(params: object) -> dict[str, object]:
    """The settings of a payload index that change results, in a form that can be compared."""
    if isinstance(params, models.TextIndexParams):
        return {
            "type": "text",
            "tokenizer": params.tokenizer,
            "lowercase": params.lowercase is not False,
            "stopwords": params.stopwords,
            "stemmer": getattr(params.stemmer, "language", params.stemmer),
            "scoring": params.scoring is not None and params.scoring is not False,
        }
    if isinstance(params, models.KeywordIndexParams):
        return {"type": "keyword", "is_tenant": bool(params.is_tenant)}
    return {"type": repr(params)}


def _user_filter(user_id: UUID, document_ids: list[UUID] | None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=str(user_id)))
    ]
    if document_ids is not None:
        must.append(_document_condition(document_ids))
    return models.Filter(must=must)


def _document_condition(document_ids: list[UUID]) -> models.FieldCondition:
    return models.FieldCondition(
        key="document_id", match=models.MatchAny(any=[str(d) for d in document_ids])
    )


def _ordered(points: list[models.ScoredPoint]) -> list[UUID]:
    """By score, best first; equal scores by ID. That fixes the order of the points Qdrant
    returned, not which of many equally scored points it returns."""
    ranked = sorted(points, key=lambda point: (-point.score, str(point.id)))
    return [UUID(str(point.id)) for point in ranked]
