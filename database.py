"""
Database layer for TruthLens AI using Python's built-in SQLite3.
Manages user accounts, password reset codes, and detection history records.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "truthlens.db")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_db_connection() -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create database tables and indexes if they do not already exist."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Security Analyst',
                organization TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS password_resets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                reset_code TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                media_type TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
                file_name TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                confidence REAL NOT NULL,
                ai_probability REAL NOT NULL,
                real_probability REAL NOT NULL,
                model_name TEXT NOT NULL,
                analysis_details TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_detections_user_created ON detections (user_id, created_at DESC);"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);"
        )

        conn.commit()
    finally:
        conn.close()


def serialize_user(row: sqlite3.Row) -> dict:
    """Convert a SQLite user row into a safe public dictionary (excluding password_hash)."""
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "organization": row["organization"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def serialize_detection(row: sqlite3.Row, include_details: bool = True) -> dict:
    """Convert a SQLite detection row into a JSON-serializable dictionary."""
    details = {}
    if include_details and row["analysis_details"]:
        try:
            details = json.loads(row["analysis_details"])
        except (ValueError, TypeError):
            details = {}

    payload = {
        "id": row["id"],
        "user_id": row["user_id"],
        "media_type": row["media_type"],
        "file_name": row["file_name"],
        "stored_filename": row["stored_filename"],
        "file_size": row["file_size"],
        "verdict": row["verdict"],
        "confidence": row["confidence"],
        "ai_probability": row["ai_probability"],
        "real_probability": row["real_probability"],
        "model_name": row["model_name"],
        "created_at": row["created_at"],
    }
    if include_details:
        payload["analysis_details"] = details
    return payload


def create_detection_record(
    user_id: int,
    media_type: str,
    file_name: str,
    stored_filename: str,
    file_size: int,
    verdict: str,
    confidence: float,
    ai_probability: float,
    real_probability: float,
    model_name: str,
    analysis_details: dict,
) -> dict:
    """Insert a new image or video detection record and return the saved item."""
    now = utc_now_iso()
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO detections (
                user_id, media_type, file_name, stored_filename, file_size,
                verdict, confidence, ai_probability, real_probability,
                model_name, analysis_details, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                media_type,
                file_name,
                stored_filename,
                file_size,
                verdict,
                confidence,
                ai_probability,
                real_probability,
                model_name,
                json.dumps(analysis_details),
                now,
            ),
        )
        detection_id = cursor.lastrowid
        conn.commit()
        row = conn.execute(
            "SELECT * FROM detections WHERE id = ?", (detection_id,)
        ).fetchone()
        return serialize_detection(row, include_details=True)
    finally:
        conn.close()


def get_dashboard_stats(user_id: int) -> dict:
    """Compute real-time aggregated statistics and recent history for a user's dashboard."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT media_type, verdict, confidence, created_at
            FROM detections
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()

        total_images = 0
        total_videos = 0
        ai_detected = 0
        real_detected = 0
        manipulated_detected = 0
        uncertain_detected = 0
        confidence_sum = 0.0

        for r in rows:
            if r["media_type"] == "image":
                total_images += 1
            elif r["media_type"] == "video":
                total_videos += 1

            verdict = r["verdict"]
            if verdict == "AI Generated":
                ai_detected += 1
            elif verdict == "Real / Original":
                real_detected += 1
            elif verdict == "Possibly Manipulated":
                manipulated_detected += 1
            else:
                uncertain_detected += 1

            confidence_sum += float(r["confidence"] or 0.0)

        recent_rows = conn.execute(
            """
            SELECT *
            FROM detections
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 8
            """,
            (user_id,),
        ).fetchall()

        total_files = len(rows)
        avg_confidence = round(confidence_sum / total_files, 1) if total_files > 0 else 0.0

        return {
            "total_analyses": total_files,
            "total_images": total_images,
            "total_videos": total_videos,
            "ai_detected": ai_detected,
            "real_detected": real_detected,
            "manipulated_detected": manipulated_detected,
            "uncertain_detected": uncertain_detected,
            "average_confidence": avg_confidence,
            "recent_detections": [
                serialize_detection(r, include_details=False) for r in recent_rows
            ],
        }
    finally:
        conn.close()


def query_history(
    user_id: int,
    search: str = "",
    media_type: str = "all",
    verdict: str = "all",
) -> list:
    """Search and filter a user's detection history."""
    conn = get_db_connection()
    try:
        sql = "SELECT * FROM detections WHERE user_id = ?"
        params: list = [user_id]

        if media_type in ("image", "video"):
            sql += " AND media_type = ?"
            params.append(media_type)

        if verdict and verdict != "all":
            sql += " AND verdict = ?"
            params.append(verdict)

        if search:
            sql += " AND LOWER(file_name) LIKE ?"
            params.append(f"%{search.strip().lower()}%")

        sql += " ORDER BY created_at DESC, id DESC"
        rows = conn.execute(sql, params).fetchall()
        return [serialize_detection(r, include_details=False) for r in rows]
    finally:
        conn.close()


def get_detection_by_id(user_id: int, detection_id: int):
    """Fetch a single detection record owned by user_id, or None."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM detections WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        ).fetchone()
        return serialize_detection(row, include_details=True) if row else None
    finally:
        conn.close()


def delete_detection_record(user_id: int, detection_id: int):
    """Delete a detection record owned by user_id and return its stored_filename if deleted."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT stored_filename FROM detections WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "DELETE FROM detections WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        )
        conn.commit()
        return row["stored_filename"]
    finally:
        conn.close()
