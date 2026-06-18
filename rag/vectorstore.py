from __future__ import annotations

from typing import Any
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor
import json

from rag.chunker import DocumentChunk
from utils.config import settings
from utils.logger import logger

BATCH_SIZE = 50

# Connection pool for better performance
_connection_pool = None

def get_connection_pool():
    """Get or create connection pool."""
    global _connection_pool
    if _connection_pool is None:
        try:
            _connection_pool = pool.SimpleConnectionPool(
                minconn=1,
                maxconn=10,
                dsn=settings.DATABASE_URL
            )
            logger.info("Database connection pool created")
        except Exception as e:
            logger.error(f"Failed to create connection pool: {e}")
            raise
    return _connection_pool


class VectorStore:
    """
    Direct PostgreSQL vector store using pgvector.
    Tables: kb_documents → kb_chunks → kb_embeddings (cascade delete).
    """

    def __init__(self) -> None:
        self._connection_string = settings.DATABASE_URL
        self._cached_chunk_count: int | None = None
        self._cached_doc_count: int | None = None

    def _get_connection(self):
        """Get a connection from the pool."""
        try:
            pool = get_connection_pool()
            conn = pool.getconn()
            return conn
        except Exception as e:
            logger.error(f"Failed to get connection from pool: {e}")
            raise
        except psycopg2.Error as e:
            logger.error(f"Database connection failed: {e}")
            raise

    def _release_connection(self, conn):
        """Release a connection back to the pool."""
        try:
            pool = get_connection_pool()
            pool.putconn(conn)
        except Exception as e:
            logger.error(f"Failed to release connection to pool: {e}")

    def get_chunk_count(self) -> int:
        if self._cached_chunk_count is not None:
            return self._cached_chunk_count
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM kb_chunks;")
            count = cursor.fetchone()[0]
            cursor.close()
            self._cached_chunk_count = count
        except Exception as e:
            logger.error(f"Failed to get chunk count: {e}")
            self._cached_chunk_count = 0
        finally:
            if conn:
                self._release_connection(conn)
        return self._cached_chunk_count

    def get_document_count(self) -> int:
        if self._cached_doc_count is not None:
            return self._cached_doc_count
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM kb_documents;")
            count = cursor.fetchone()[0]
            cursor.close()
            self._cached_doc_count = count
        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            self._cached_doc_count = 0
        finally:
            if conn:
                self._release_connection(conn)
        return self._cached_doc_count

    def _reset_cache(self) -> None:
        self._cached_chunk_count = None
        self._cached_doc_count = None

    def get_indexed_documents(self) -> dict[str, str]:
        """Returns {file_name: sha256} for all documents."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute("SELECT file_name, sha256 FROM kb_documents;")
            rows = cursor.fetchall()
            cursor.close()
            return {row["file_name"]: row["sha256"] or "" for row in rows}
        except Exception as e:
            logger.error(f"Failed to get indexed documents: {e}")
            return {}
        finally:
            if conn:
                self._release_connection(conn)

    def list_documents(self) -> list[dict]:
        """Returns all document metadata ordered by upload time."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute(
                "SELECT document_id, file_name, title, uploaded_at FROM kb_documents ORDER BY uploaded_at DESC;"
            )
            rows = cursor.fetchall()
            cursor.close()
            return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []
        finally:
            if conn:
                self._release_connection(conn)

    def remove_document(self, file_name: str) -> None:
        """Delete document — manually delete chunks and embeddings first."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # Get document_id first
            cursor.execute("SELECT document_id FROM kb_documents WHERE file_name = %s;", (file_name,))
            result = cursor.fetchone()
            if not result:
                cursor.close()
                return
            
            document_id = result[0]
            
            # Delete embeddings first
            cursor.execute("""
                DELETE FROM kb_embeddings
                WHERE chunk_id IN (
                    SELECT chunk_id FROM kb_chunks WHERE document_id = %s
                );
            """, (document_id,))
            
            # Delete chunks
            cursor.execute("DELETE FROM kb_chunks WHERE document_id = %s;", (document_id,))
            
            # Delete document
            cursor.execute("DELETE FROM kb_documents WHERE file_name = %s;", (file_name,))
            
            conn.commit()
            cursor.close()
            self._reset_cache()
            logger.info(f"Deleted document: {file_name}")
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            raise
        finally:
            if conn:
                self._release_connection(conn)

    def index_document(
        self,
        *,
        file_name: str,
        title: str,
        sha256: str,
        chunks: list[DocumentChunk],
        embedding_engine: Any,
    ) -> None:
        """Insert document, chunks, and embeddings."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Insert document
            cursor.execute(
                "INSERT INTO kb_documents (file_name, title, sha256) VALUES (%s, %s, %s) RETURNING document_id;",
                (file_name, title, sha256),
            )
            doc_id = cursor.fetchone()[0]

            if not chunks:
                conn.commit()
                cursor.close()
                return

            # Insert chunks
            chunk_rows = [
                (doc_id, c.text, idx)
                for idx, c in enumerate(chunks)
            ]

            all_chunk_ids: list[int] = []
            for i in range(0, len(chunk_rows), BATCH_SIZE):
                batch = chunk_rows[i : i + BATCH_SIZE]
                for doc_id_val, chunk_text, chunk_index in batch:
                    cursor.execute(
                        "INSERT INTO kb_chunks (document_id, chunk_text, chunk_index) VALUES (%s, %s, %s) RETURNING chunk_id;",
                        (doc_id_val, chunk_text, chunk_index),
                    )
                    all_chunk_ids.append(cursor.fetchone()[0])

            # Generate embeddings
            texts = [c.text for c in chunks]
            vectors = embedding_engine.encode(texts)

            # Insert embeddings
            embedding_rows = [
                (all_chunk_ids[idx], vectors[idx].tolist(), settings.EMBEDDING_MODEL)
                for idx in range(len(all_chunk_ids))
            ]

            for i in range(0, len(embedding_rows), BATCH_SIZE):
                batch = embedding_rows[i : i + BATCH_SIZE]
                for chunk_id, embedding, model in batch:
                    cursor.execute(
                        "INSERT INTO kb_embeddings (chunk_id, embedding, embedding_model) VALUES (%s, %s, %s);",
                        (chunk_id, embedding, model),
                    )

            conn.commit()
            cursor.close()
            self._reset_cache()
            logger.info(f"Indexed '{file_name}': {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Failed to index document: {e}")
            raise
        finally:
            if conn:
                self._release_connection(conn)

    def get_chunks_by_document(self, file_name: str) -> list[dict]:
        """Get all chunks for a specific document by file name."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)

            sql = """
            SELECT
                kc.chunk_id,
                kc.chunk_text,
                kd.file_name,
                kd.title
            FROM kb_chunks kc
            JOIN kb_documents kd ON kd.document_id = kc.document_id
            WHERE kd.file_name = %s
            ORDER BY kc.chunk_id;
            """

            cursor.execute(sql, (file_name,))
            rows = cursor.fetchall()
            cursor.close()

            return [
                {
                    "chunk_id": row["chunk_id"],
                    "chunk_text": row["chunk_text"],
                    "source": row["file_name"],
                    "title": row.get("title", ""),
                    "similarity": 1.0,  # Direct match, so high similarity
                }
                for row in rows
            ]
        except Exception as e:
            logger.error(f"Failed to get chunks by document: {e}")
            return []
        finally:
            if conn:
                self._release_connection(conn)

    def semantic_search(self, *, embedding_engine: Any, query: str, limit: int) -> list[dict]:
        """Vector similarity search using pgvector."""
        query_text = query.strip()
        if not query_text:
            return []

        try:
            query_vector = embedding_engine.encode([query_text])[0].tolist()

            conn = self._get_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)

            # Use pgvector similarity search with cosine distance
            sql = """
            SELECT
                kc.chunk_id,
                kc.chunk_text,
                kd.file_name,
                kd.title,
                (ke.embedding <=> %s::vector) as cosine_distance
            FROM kb_embeddings ke
            JOIN kb_chunks kc ON kc.chunk_id = ke.chunk_id
            JOIN kb_documents kd ON kd.document_id = kc.document_id
            ORDER BY ke.embedding <=> %s::vector
            LIMIT %s;
            """

            cursor.execute(sql, (query_vector, query_vector, limit))
            rows = cursor.fetchall()
            cursor.close()

            logger.info(f"Semantic search for '{query_text}' returned {len(rows)} results")
            if rows:
                logger.info(f"Top result: {rows[0]['file_name']} with cosine_distance {rows[0]['cosine_distance']:.4f}")

            return [
                {
                    "chunk_id": row["chunk_id"],
                    "chunk_text": row["chunk_text"],
                    "source": row["file_name"],
                    "title": row.get("title", ""),
                    "similarity": 1.0 - float(row["cosine_distance"]),  # Convert cosine distance to similarity
                }
                for row in rows
            ]
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return []
        finally:
            if conn:
                self._release_connection(conn)
