
import json
import sqlite3
import uuid
import hashlib
from pathlib import Path
from datetime import datetime
from io import StringIO

import pandas as pd


# ============================================================
# STORAGE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nova_history.db"
UPLOAD_DIR = BASE_DIR / "chat_uploads"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_storage():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT DEFAULT 'General Conversation',
                dataset_path TEXT,
                dataset_filename TEXT,
                dataset_sheet TEXT,
                dataset_hash TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                source_label TEXT,
                result_json TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def create_conversation(source="General Conversation"):

    conversation_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO conversations (
                id, title, source, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            conversation_id,
            "New Chat",
            source,
            now,
            now
        ))

    return conversation_id


def list_conversations(limit=30):

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM conversations
            ORDER BY updated_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def update_conversation(conversation_id, **fields):

    allowed_fields = {
        "title",
        "source",
        "dataset_path",
        "dataset_filename",
        "dataset_sheet",
        "dataset_hash",
    }

    updates = {
        key: value
        for key, value in fields.items()
        if key in allowed_fields
    }

    if not updates:
        return

    updates["updated_at"] = datetime.now().isoformat(
        timespec="seconds"
    )

    set_clause = ", ".join(
        f"{key} = ?" for key in updates
    )

    values = list(updates.values())
    values.append(conversation_id)

    with get_connection() as conn:
        conn.execute(
            f"""
            UPDATE conversations
            SET {set_clause}
            WHERE id = ?
            """,
            values
        )


def load_conversation(conversation_id):

    with get_connection() as conn:

        conversation = conn.execute("""
            SELECT *
            FROM conversations
            WHERE id = ?
        """, (conversation_id,)).fetchone()

        if conversation is None:
            return None

        messages = conn.execute("""
            SELECT *
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()

    result_messages = []

    for row in messages:

        message = dict(row)

        if message.get("result_json"):
            message["result"] = deserialize_result(
                message["result_json"]
            )
        else:
            message["result"] = None

        result_messages.append(message)

    return {
        "conversation": dict(conversation),
        "messages": result_messages
    }


def delete_conversation(conversation_id):

    with get_connection() as conn:
        conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (conversation_id,))

    # Hapus folder dataset milik percakapan ini.
    import shutil

    folder = UPLOAD_DIR / conversation_id

    if folder.exists():
        shutil.rmtree(folder)


# ============================================================
# MESSAGE MANAGEMENT
# ============================================================

def serialize_result(result):

    if not result:
        return None

    payload = dict(result)

    dataframe = payload.get("data")

    if isinstance(dataframe, pd.DataFrame):
        payload["data"] = {
            "__nova_type__": "dataframe",
            "value": dataframe.to_json(
                orient="split",
                date_format="iso"
            )
        }

    return json.dumps(payload, default=str)


def deserialize_result(result_json):

    payload = json.loads(result_json)

    data = payload.get("data")

    if (
        isinstance(data, dict)
        and data.get("__nova_type__") == "dataframe"
    ):
        payload["data"] = pd.read_json(
            StringIO(data["value"]),
            orient="split"
        )

    return payload


def save_message(
    conversation_id,
    role,
    content,
    source_label=None,
    result=None
):

    now = datetime.now().isoformat(timespec="seconds")

    result_json = serialize_result(result)

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                source_label,
                result_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            conversation_id,
            role,
            content,
            source_label,
            result_json,
            now
        ))

        conn.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (now, conversation_id))

        # Judul otomatis mengikuti pesan pertama pengguna.
        if role == "user":

            row = conn.execute("""
                SELECT COUNT(*) AS total
                FROM messages
                WHERE conversation_id = ?
                AND role = 'user'
            """, (conversation_id,)).fetchone()

            if row["total"] == 1:

                title = content.strip().replace("\n", " ")

                if len(title) > 50:
                    title = title[:47] + "..."

                conn.execute("""
                    UPDATE conversations
                    SET title = ?
                    WHERE id = ?
                """, (title or "New Chat", conversation_id))


# ============================================================
# DATASET STORAGE
# ============================================================

def save_dataset(
    conversation_id,
    file_bytes,
    filename,
    sheet=None
):

    folder = UPLOAD_DIR / conversation_id
    folder.mkdir(parents=True, exist_ok=True)

    safe_filename = Path(filename).name
    file_path = folder / safe_filename

    file_path.write_bytes(file_bytes)

    file_hash = hashlib.md5(file_bytes).hexdigest()

    relative_path = str(
        file_path.relative_to(BASE_DIR)
    )

    update_conversation(
        conversation_id,
        dataset_path=relative_path,
        dataset_filename=safe_filename,
        dataset_sheet=sheet,
        dataset_hash=file_hash
    )

    return {
        "path": relative_path,
        "filename": safe_filename,
        "sheet": sheet,
        "hash": file_hash
    }


def load_dataset(dataset_path):

    if not dataset_path:
        return None

    file_path = BASE_DIR / dataset_path

    if not file_path.exists():
        return None

    return file_path.read_bytes()


# Initialize database when this module is imported.
initialize_storage()
