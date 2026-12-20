"""The Qdrant index of chunks: search by meaning (vectors) and by keyword (BM25)."""

import logging
from collections.abc import Iterator
from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models

from research_assistant.chunking.model import Chunk
from research_assistant.config import get_settings
from research_assistant.search.embedder import Embedder

logger = logging.getLogger(__name__)

# Never change this: every chunk ID is derived from it, so a new value orphans stored chunks.
_CHUNK_NAMESPACE = UUID("6f0e3c1a-52d4-4b7e-9a31-8c2d5e7f1b64")
_BATCH_SIZE = 64
_KEYWORD_VECTOR = "keyword_text"


def chunk_id(document_id: UUID, chunker: str, ordinal: int) -> UUID:
    """The ID of one chunk, also its Qdrant point ID. The same input gives the same ID."""
    return uuid5(_CHUNK_NAMESPACE, f"{document_id}/{chunker}/{ordinal}")


def indexed_text(title: str, chunk: Chunk) -> str:
    """What is keyword-indexed: title, section and search text, each on its own line."""
    return "\n".join(part for part in (title, chunk.section, chunk.search_text) if part)


class ChunkIndex:
    """Chunks of every user's documents in one Qdrant collection.

    Searches go through the alias ``chunks-active``; ``add`` writes to ``collection``.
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
        self._chunker = chunker
        self._prefix = get_settings().qdrant_prefix if prefix is None else prefix
        model = embedder.model_name.split("/")[-1].replace(".", "-")
        self.collection = f"{self._prefix}chunks__{model}__{chunker}"
        self.alias = f"{self._prefix}chunks-active"

    def ensure(self) -> None:
        """Create what is missing: the collection, its payload indexes and the alias.

        Safe to call on every start. An alias that already points to another collection is
        left alone; only ``reindex`` moves it.
        """
        if not self._client.collection_exists(self.collection):
            self._client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self._embedder.dimension, distance=models.Distance.COSINE
                ),
            )
        existing = self._client.get_collection(self.collection).payload_schema
        wanted: dict[str, models.KeywordIndexParams | models.TextIndexParams] = {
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
        for field, schema in wanted.items():
            if field not in existing:
                self._client.create_payload_index(self.collection, field, field_schema=schema)

        aliases = {a.alias_name: a.collection_name for a in self._client.get_aliases().aliases}
        if self.alias not in aliases:
            self._client.update_collection_aliases(
                [
                    models.CreateAliasOperation(
                        create_alias=models.CreateAlias(
                            collection_name=self.collection, alias_name=self.alias
                        )
                    )
                ]
            )
        elif aliases[self.alias] != self.collection:
            logger.warning(
                "Alias %s points to %s, not %s; searches use the old collection until reindex "
                "moves the alias",
                self.alias,
                aliases[self.alias],
                self.collection,
            )

    def add(self, *, user_id: UUID, document_id: UUID, title: str, chunks: list[Chunk]) -> None:
        """Store the chunks of one document. Adding the same chunks again overwrites them."""
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [indexed_text(title, chunk) for chunk in batch]
            vectors = self._embedder.embed_passages([chunk.search_text for chunk in batch])
            points = [
                models.PointStruct(
                    id=str(chunk_id(document_id, self._chunker, chunk.ordinal)),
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
            self._client.delete(name, points_selector=selector, wait=True)

    def meaning(
        self, user_id: UUID, query: str, limit: int, document_ids: list[UUID] | None
    ) -> list[UUID]:
        """Chunk IDs closest in meaning to ``query``, best first."""
        if document_ids is not None and not document_ids:
            return []
        response = self._client.query_points(
            self.alias,
            query=self._embedder.embed_query(query),
            query_filter=_user_filter(user_id, document_ids),
            limit=limit,
        )
        return _ordered(response.points)

    def keyword(
        self, user_id: UUID, query: str, limit: int, document_ids: list[UUID] | None
    ) -> list[UUID]:
        """Chunk IDs that contain the words of ``query`` (word forms too), best first.

        Word frequencies are taken from this user's chunks only, so other users' files never
        change the order.
        """
        if (document_ids is not None and not document_ids) or not query.strip():
            return []
        user_only = _user_filter(user_id, None)
        response = self._client.query_points(
            self.alias,
            query=models.TextQuery(text=query),
            using=_KEYWORD_VECTOR,
            query_filter=_user_filter(user_id, document_ids),
            search_params=models.SearchParams(idf=models.IdfCorpusParams(corpus=user_only)),
            limit=limit,
        )
        return _ordered(response.points)

    def _chunks_collections(self) -> Iterator[str]:
        for collection in self._client.get_collections().collections:
            if collection.name.startswith(f"{self._prefix}chunks__"):
                yield collection.name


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
    """By score, best first; equal scores by ID so they always come out the same way."""
    ranked = sorted(points, key=lambda point: (-point.score, str(point.id)))
    return [UUID(str(point.id)) for point in ranked]
