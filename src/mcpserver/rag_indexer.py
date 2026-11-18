"""On-demand GitHub issue and repository-document indexing in Qdrant."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any


class GitHubRAGIndexer:
    """Embed GitHub text locally and store cosine vectors in Qdrant."""

    COLLECTION = "github_context"
    VECTOR_SIZE = 384

    def __init__(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            from sentence_transformers import SentenceTransformer
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise RuntimeError(
                "RAG dependencies are unavailable. Run `uv sync` in mcpserver."
            ) from exc

        model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._model = SentenceTransformer(model_name)
        self._splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self._model.tokenizer,
            chunk_size=512,
            chunk_overlap=64,
            add_start_index=True,
        )
        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        if qdrant_url:
            self._qdrant = QdrantClient(
                url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY") or None
            )
        else:
            local_path = Path(os.getenv("QDRANT_LOCAL_PATH", "data/qdrant"))
            local_path.mkdir(parents=True, exist_ok=True)
            self._qdrant = QdrantClient(path=str(local_path))

        if not self._qdrant.collection_exists(self.COLLECTION):
            self._qdrant.create_collection(
                collection_name=self.COLLECTION,
                vectors_config=VectorParams(
                    size=self.VECTOR_SIZE, distance=Distance.COSINE
                ),
            )

    def index_documents(self, documents: list[dict[str, Any]]) -> int:
        """Split, embed, and upsert documents; return the number of stored chunks."""
        from qdrant_client.models import PointStruct

        texts: list[str] = []
        payloads: list[dict[str, Any]] = []
        for document in documents:
            content = str(document.get("content", "")).strip()
            if not content:
                continue
            source = str(document["source"])
            for chunk in self._splitter.create_documents([content]):
                text = chunk.page_content.strip()
                if text:
                    texts.append(text)
                    payloads.append(
                        {
                            "source": source,
                            "repo": str(document["repo"]),
                            "kind": str(document["kind"]),
                            "text": text,
                        }
                    )

        if not texts:
            return 0
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, payload["source"] + f"#{i}")),
                vector=vector.tolist(),
                payload=payload,
            )
            for i, (vector, payload) in enumerate(zip(vectors, payloads))
        ]
        self._qdrant.upsert(collection_name=self.COLLECTION, points=points)
        return len(points)

    def search(
        self, query: str, *, repo_filter: str | None = None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Return the nearest indexed chunks, optionally constrained to one repo."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        vector = self._model.encode(query, normalize_embeddings=True).tolist()
        query_filter = (
            Filter(
                must=[
                    FieldCondition(key="repo", match=MatchValue(value=repo_filter))
                ]
            )
            if repo_filter
            else None
        )
        response = self._qdrant.query_points(
            collection_name=self.COLLECTION,
            query=vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                **(point.payload or {}),
                "score": point.score,
            }
            for point in response.points
        ]
