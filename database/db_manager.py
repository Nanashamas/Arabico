"""
ArabicDoc Intelligence - SQLite Database Manager
================================================
Handles all persistent CRUD operations, non-destructive schema migrations,
and transactional management for documents, pages, chunks, and search analytics.
"""

import sqlite3
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
from contextlib import contextmanager
from config.settings import DB_PATH, BASE_DIR
from database.models import Document, DocumentChunk, DocumentPage, User

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite connections, non-destructive migrations, and queries for ArabicDoc Intelligence."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def get_connection(self):
        """Create and yield a managed SQLite connection, closing it upon exit."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        """
        Initialize database schema from schema.sql and perform non-destructive
        schema migrations to ensure existing tables match current models.
        """
        schema_path = BASE_DIR / "database" / "schema.sql"
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found at {schema_path}")

        with open(schema_path, "r", encoding="utf-8") as f:
            schema_sql = f.read()

        with self.get_connection() as conn:
            conn.executescript(schema_sql)
            conn.commit()

            # Non-destructive migrations
            self._migrate_schema(conn)

        logger.info("Database schema initialized and verified successfully.")

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Apply non-destructive schema upgrades to existing databases."""
        cursor = conn.cursor()

        # Check 'documents' table columns
        doc_cols = [r[1] for r in cursor.execute("PRAGMA table_info(documents)").fetchall()]
        if "confirmed_title" not in doc_cols:
            logger.info("Migrating schema: adding 'confirmed_title' to 'documents' table.")
            cursor.execute("ALTER TABLE documents ADD COLUMN confirmed_title TEXT")
            cursor.execute("UPDATE documents SET confirmed_title = extracted_title WHERE confirmed_title IS NULL")
            conn.commit()

        # Check 'document_chunks' table columns
        chunk_cols = [r[1] for r in cursor.execute("PRAGMA table_info(document_chunks)").fetchall()]
        if "embedding" not in chunk_cols:
            logger.info("Migrating schema: adding 'embedding' BLOB to 'document_chunks' table.")
            cursor.execute("ALTER TABLE document_chunks ADD COLUMN embedding BLOB")
            conn.commit()

    # -------------------------------------------------------------------------
    # Document Operations
    # -------------------------------------------------------------------------

    def insert_document(self, doc: Document) -> int:
        """Insert a new document record and return its generated ID."""
        confirmed = doc.confirmed_title or doc.extracted_title
        sql = """
        INSERT INTO documents (
            original_filename, extracted_title, confirmed_title, final_filename, file_path,
            page_count, file_size_bytes, extraction_method, processing_status,
            has_ocr, ocr_page_count, full_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            doc.original_filename,
            doc.extracted_title,
            confirmed,
            doc.final_filename,
            str(doc.file_path),
            doc.page_count,
            doc.file_size_bytes,
            doc.extraction_method,
            doc.processing_status,
            1 if doc.has_ocr else 0,
            doc.ocr_page_count,
            doc.full_text
        )
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            doc_id = cursor.lastrowid
            conn.commit()
            return doc_id

    def update_document(self, doc: Document) -> bool:
        """Update an existing document record."""
        confirmed = doc.confirmed_title or doc.extracted_title
        sql = """
        UPDATE documents SET
            extracted_title = ?,
            confirmed_title = ?,
            final_filename = ?,
            file_path = ?,
            page_count = ?,
            file_size_bytes = ?,
            extraction_method = ?,
            processing_status = ?,
            has_ocr = ?,
            ocr_page_count = ?,
            full_text = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """
        params = (
            doc.extracted_title,
            confirmed,
            doc.final_filename,
            str(doc.file_path),
            doc.page_count,
            doc.file_size_bytes,
            doc.extraction_method,
            doc.processing_status,
            1 if doc.has_ocr else 0,
            doc.ocr_page_count,
            doc.full_text,
            doc.id
        )
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
            return cursor.rowcount > 0

    def get_document_by_id(self, doc_id: int) -> Optional[Document]:
        """Fetch a single document by primary key."""
        sql = "SELECT * FROM documents WHERE id = ?"
        with self.get_connection() as conn:
            row = conn.execute(sql, (doc_id,)).fetchone()
            if not row:
                return None
            return self._row_to_document(row)

    def get_document_by_filename(self, filename: str) -> Optional[Document]:
        """Fetch document by final_filename or original_filename."""
        sql = "SELECT * FROM documents WHERE final_filename = ? OR original_filename = ? LIMIT 1"
        with self.get_connection() as conn:
            row = conn.execute(sql, (filename, filename)).fetchone()
            if not row:
                return None
            return self._row_to_document(row)

    def get_all_documents(self) -> List[Document]:
        """Fetch all documents ordered by upload date descending."""
        sql = "SELECT * FROM documents ORDER BY created_at DESC"
        with self.get_connection() as conn:
            rows = conn.execute(sql).fetchall()
            return [self._row_to_document(r) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and cascade-delete its pages and chunks."""
        sql = "DELETE FROM documents WHERE id = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (doc_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Compute aggregate system statistics for the dashboard."""
        with self.get_connection() as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            total_pages = conn.execute("SELECT COALESCE(SUM(page_count), 0) FROM documents").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            ocr_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE has_ocr = 1").fetchone()[0]
            direct_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE extraction_method = 'direct'").fetchone()[0]
            mixed_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE extraction_method = 'mixed'").fetchone()[0]
            pure_ocr_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE extraction_method = 'ocr'").fetchone()[0]

            return {
                "total_docs": total_docs,
                "total_pages": total_pages,
                "total_chunks": total_chunks,
                "ocr_docs": ocr_docs,
                "direct_docs": direct_docs,
                "mixed_docs": mixed_docs,
                "pure_ocr_docs": pure_ocr_docs,
            }

    # -------------------------------------------------------------------------
    # Page Operations
    # -------------------------------------------------------------------------

    def insert_pages(self, pages: List[DocumentPage]) -> None:
        """Batch insert document page records."""
        sql = """
        INSERT INTO pages (
            document_id, page_number, original_text, normalized_text, extraction_method
        ) VALUES (?, ?, ?, ?, ?)
        """
        rows = [
            (
                p.document_id,
                p.page_number,
                p.original_text,
                p.normalized_text,
                p.extraction_method
            )
            for p in pages
        ]
        with self.get_connection() as conn:
            conn.executemany(sql, rows)
            conn.commit()

    def get_pages_for_document(self, doc_id: int) -> List[DocumentPage]:
        """Fetch all pages for a document ordered by page number."""
        sql = "SELECT * FROM pages WHERE document_id = ? ORDER BY page_number ASC"
        with self.get_connection() as conn:
            rows = conn.execute(sql, (doc_id,)).fetchall()
            return [self._row_to_page(r) for r in rows]

    def get_page(self, doc_id: int, page_number: int) -> Optional[DocumentPage]:
        """Fetch a specific page of a document."""
        sql = "SELECT * FROM pages WHERE document_id = ? AND page_number = ? LIMIT 1"
        with self.get_connection() as conn:
            row = conn.execute(sql, (doc_id, page_number)).fetchone()
            if not row:
                return None
            return self._row_to_page(row)

    def delete_pages_for_document(self, doc_id: int) -> None:
        """Delete all pages for a specific document."""
        sql = "DELETE FROM pages WHERE document_id = ?"
        with self.get_connection() as conn:
            conn.execute(sql, (doc_id,))
            conn.commit()

    # -------------------------------------------------------------------------
    # Chunk Operations
    # -------------------------------------------------------------------------

    def insert_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Batch insert document chunks including optional embedding BLOBs."""
        sql = """
        INSERT INTO document_chunks (
            document_id, page_number, chunk_index, raw_text, clean_text,
            word_count, char_count, embedding_index, embedding
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                c.document_id,
                c.page_number,
                c.chunk_index,
                c.raw_text,
                c.clean_text,
                c.word_count,
                c.char_count,
                c.embedding_index,
                c.embedding
            )
            for c in chunks
        ]
        with self.get_connection() as conn:
            conn.executemany(sql, rows)
            conn.commit()

    def get_chunks_for_document(self, doc_id: int) -> List[DocumentChunk]:
        """Fetch all chunks belonging to a document ordered by page and index."""
        sql = """
        SELECT * FROM document_chunks
        WHERE document_id = ?
        ORDER BY page_number ASC, chunk_index ASC
        """
        with self.get_connection() as conn:
            rows = conn.execute(sql, (doc_id,)).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Fetch all chunks across all documents."""
        sql = "SELECT * FROM document_chunks ORDER BY id ASC"
        with self.get_connection() as conn:
            rows = conn.execute(sql).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def delete_chunks_for_document(self, doc_id: int) -> None:
        """Delete chunks for a specific document."""
        sql = "DELETE FROM document_chunks WHERE document_id = ?"
        with self.get_connection() as conn:
            conn.execute(sql, (doc_id,))
            conn.commit()

    # -------------------------------------------------------------------------
    # User Authentication & Session Persistence Operations
    # -------------------------------------------------------------------------

    def create_user(self, full_name: str, email: str, password_hash: str) -> int:
        """Create a new user account and return its user ID."""
        sql = "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (full_name.strip(), email.strip().lower(), password_hash))
            conn.commit()
            return cursor.lastrowid

    def get_user_by_email(self, email: str) -> Optional[User]:
        """Look up a user by normalized lowercase email."""
        sql = "SELECT * FROM users WHERE email = ?"
        with self.get_connection() as conn:
            row = conn.execute(sql, (email.strip().lower(),)).fetchone()
            if not row:
                return None
            return self._row_to_user(row)

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        """Look up a user by ID."""
        sql = "SELECT * FROM users WHERE id = ?"
        with self.get_connection() as conn:
            row = conn.execute(sql, (user_id,)).fetchone()
            if not row:
                return None
            return self._row_to_user(row)

    def create_session(self, token: str, user_id: int, expires_at: str) -> None:
        """Persist a login session token in SQLite."""
        sql = "INSERT INTO user_sessions (token, user_id, expires_at) VALUES (?, ?, ?)"
        with self.get_connection() as conn:
            conn.execute(sql, (token, user_id, expires_at))
            conn.commit()

    def get_user_by_session_token(self, token: str) -> Optional[User]:
        """Resolve an active, non-expired session token to its User."""
        if not token:
            return None
        sql = """
        SELECT u.* FROM users u
        INNER JOIN user_sessions s ON s.user_id = u.id
        WHERE s.token = ? AND s.expires_at > CURRENT_TIMESTAMP
        """
        with self.get_connection() as conn:
            row = conn.execute(sql, (token,)).fetchone()
            if not row:
                return None
            return self._row_to_user(row)

    def delete_session(self, token: str) -> None:
        """Invalidate a session token on logout."""
        if not token:
            return
        with self.get_connection() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token = ?", (token,))
            conn.commit()

    def cleanup_expired_sessions(self) -> None:
        """Remove expired session tokens."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM user_sessions WHERE expires_at <= CURRENT_TIMESTAMP")
            conn.commit()

    # -------------------------------------------------------------------------
    # Analytics / Queries
    # -------------------------------------------------------------------------

    def log_search_query(self, query: str, mode: str, count: int, exec_time_ms: float) -> None:
        """Log search query execution for analytics."""
        sql = """
        INSERT INTO search_queries (query_text, search_mode, results_count, execution_time_ms)
        VALUES (?, ?, ?, ?)
        """
        with self.get_connection() as conn:
            conn.execute(sql, (query, mode, count, exec_time_ms))
            conn.commit()

    def get_recent_searches(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent search queries."""
        sql = "SELECT * FROM search_queries ORDER BY created_at DESC LIMIT ?"
        with self.get_connection() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
            return [dict(r) for r in rows]

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    def _row_to_document(self, row: sqlite3.Row) -> Document:
        confirmed = row["confirmed_title"] if "confirmed_title" in row.keys() else None
        return Document(
            id=row["id"],
            original_filename=row["original_filename"],
            extracted_title=row["extracted_title"],
            confirmed_title=confirmed or row["extracted_title"],
            final_filename=row["final_filename"],
            file_path=row["file_path"],
            page_count=row["page_count"],
            file_size_bytes=row["file_size_bytes"],
            extraction_method=row["extraction_method"],
            processing_status=row["processing_status"],
            has_ocr=bool(row["has_ocr"]),
            ocr_page_count=row["ocr_page_count"],
            full_text=row["full_text"],
            created_at=row["created_at"],
            updated_at=row["updated_at"]
        )

    def _row_to_page(self, row: sqlite3.Row) -> DocumentPage:
        return DocumentPage(
            id=row["id"],
            document_id=row["document_id"],
            page_number=row["page_number"],
            original_text=row["original_text"],
            normalized_text=row["normalized_text"],
            extraction_method=row["extraction_method"],
            created_at=row["created_at"]
        )

    def _row_to_user(self, row: sqlite3.Row) -> User:
        return User(
            id=row["id"],
            full_name=row["full_name"],
            email=row["email"],
            password_hash=row["password_hash"],
            created_at=row["created_at"]
        )

    def _row_to_chunk(self, row: sqlite3.Row) -> DocumentChunk:
        embedding_blob = row["embedding"] if "embedding" in row.keys() else None
        return DocumentChunk(
            id=row["id"],
            document_id=row["document_id"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            raw_text=row["raw_text"],
            clean_text=row["clean_text"],
            word_count=row["word_count"],
            char_count=row["char_count"],
            embedding_index=row["embedding_index"],
            embedding=embedding_blob,
            created_at=row["created_at"]
        )
