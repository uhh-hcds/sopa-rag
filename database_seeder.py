import os
import json
import sqlite3
import hashlib
import secrets
from pathlib import Path

from app_config import DB_FILE, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME

# Paths to the AI team JSON output files
ANNOTATED_DIR = Path("annotated/annotation")
EVIDENCE_DIR = Path("annotated/evidence")
REJECTED_DIR = Path("annotated/rejected")
ANNOTATION_LOG_DIR = Path("annotated/log")
CONVERSION_OUTPUT_DIR = Path("data/conversion_output")
UPLOAD_DIR = Path("uploads")
HIGHLIGHT_OUTPUT_DIR = Path("outputs/annotations_highlights")

def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
    return f"pbkdf2$sha256$260000${salt}${dk.hex()}"


def _ensure_tables(cursor):
    """Create tables if they don't exist — makes seeder safe to run before main.py."""
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, filename TEXT, doc_type TEXT,
            upload_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'processed', is_deleted INTEGER DEFAULT 0
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ai_annotations (
            id TEXT PRIMARY KEY, document_id TEXT, recommendation_type TEXT,
            annotation_data TEXT, evidence_data TEXT,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        )
    ''')
    # Persisted RAG-facing state — mirrors the schema evolution in main.py
    for rag_ddl in (
        "ALTER TABLE ai_annotations ADD COLUMN rag_status TEXT DEFAULT 'eligible'",
        "ALTER TABLE ai_annotations ADD COLUMN final_data TEXT",
        "ALTER TABLE ai_annotations ADD COLUMN final_source TEXT",
        "ALTER TABLE ai_annotations ADD COLUMN rag_updated_at DATETIME",
        "ALTER TABLE ai_annotations ADD COLUMN acceptance_level TEXT DEFAULT 'default'",
        "ALTER TABLE ai_annotations ADD COLUMN confirmed_count INTEGER DEFAULT 0",
    ):
        try:
            cursor.execute(rag_ddl)
        except sqlite3.OperationalError:
            pass
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS doctor_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT, annotation_id TEXT,
            doctor_name TEXT, action TEXT, refined_data TEXT,
            review_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (annotation_id) REFERENCES ai_annotations(id)
        )
    ''')
    # Mirrors main.py setup_database() — was previously missing here entirely
    # (the seeder never created this table, relying on main.py having run
    # first). Now required: the ai_annotations_cleanup_dependents trigger
    # below references it on every delete, including the seeder's own
    # full-table wipe on re-seed.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conflict_resolutions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotation_id TEXT UNIQUE NOT NULL,
            resolved_by TEXT NOT NULL,
            resolution TEXT NOT NULL CHECK(resolution IN ('accept','reject')),
            note TEXT,
            resolved_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            chosen_refiner_name TEXT,
            FOREIGN KEY (annotation_id) REFERENCES ai_annotations(id)
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Normal User',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            is_active INTEGER DEFAULT 1,
            last_active DATETIME
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_by TEXT
        )
    ''')
    cursor.execute(
        "INSERT OR IGNORE INTO app_settings (key, value, updated_by) VALUES ('consensus_n', '2', 'system')"
    )

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS pdf_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT UNIQUE NOT NULL,
            pdf_name TEXT,
            pdf_path TEXT,
            pdf_type TEXT,
            converted_json_path TEXT,
            annotated_json_path TEXT,
            evidence_json_path TEXT,
            rejected_json_path TEXT,
            annotation_log_path TEXT,
            highlight_summary_path TEXT,
            is_deleted INTEGER DEFAULT 0
        )
    ''')
    pdf_columns = {row[1] for row in cursor.execute("PRAGMA table_info(pdf_documents)").fetchall()}
    if "pdf_key" in pdf_columns and "document_id" not in pdf_columns:
        cursor.execute("ALTER TABLE pdf_documents RENAME COLUMN pdf_key TO document_id")
        pdf_columns.remove("pdf_key")
        pdf_columns.add("document_id")
    if "is_deleted" not in pdf_columns:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN is_deleted INTEGER DEFAULT 0")
    if "highlight_summary_path" not in pdf_columns:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN highlight_summary_path TEXT")

    # Database-level RAG enforcement — mirrors main.py setup_database(). Keeps
    # final_data/rag_status correct regardless of which code path writes to
    # ai_annotations (src/orchestrator.py is intentionally not modified for
    # this feature — see main.py for the full rationale).
    cursor.execute("DROP TRIGGER IF EXISTS ai_annotations_default_final_data")
    cursor.execute('''
        CREATE TRIGGER ai_annotations_default_final_data
        AFTER INSERT ON ai_annotations
        WHEN NEW.final_data IS NULL
        BEGIN
            UPDATE ai_annotations
            SET final_data = NEW.annotation_data,
                rag_updated_at = CURRENT_TIMESTAMP
            WHERE id = NEW.id;
        END
    ''')
    cursor.execute("DROP TRIGGER IF EXISTS ai_annotations_cleanup_dependents")
    cursor.execute('''
        CREATE TRIGGER ai_annotations_cleanup_dependents
        AFTER DELETE ON ai_annotations
        BEGIN
            DELETE FROM doctor_reviews WHERE annotation_id = OLD.id;
            DELETE FROM conflict_resolutions WHERE annotation_id = OLD.id;
        END
    ''')

    # RAG read contract view — mirrors the definition in main.py setup_database()
    cursor.execute("DROP VIEW IF EXISTS rag_export_ready")
    cursor.execute('''
        CREATE VIEW rag_export_ready AS
        SELECT a.id,
               a.document_id,
               a.recommendation_type,
               a.final_data,
               a.final_source,
               a.acceptance_level,
               a.confirmed_count,
               a.rag_updated_at,
               d.filename,
               d.doc_type
        FROM ai_annotations a
        JOIN documents d ON d.id = a.document_id
        WHERE a.rag_status = 'eligible'
          AND d.is_deleted = 0
          AND d.status = 'processed'
    ''')

def _path_if_exists(path: Path) -> str | None:
    return path.as_posix() if path.exists() else None


def _find_pdf_path(doc_key: str, filename: str) -> Path | None:
    candidates = [UPLOAD_DIR / filename, UPLOAD_DIR / f"{doc_key}.pdf"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _insert_pdf_document(cursor, doc_key: str, filename: str, document_type: str) -> None:
    pdf_path = _find_pdf_path(doc_key, filename)
    cursor.execute('''
        INSERT INTO pdf_documents (
            document_id, pdf_name, pdf_path, pdf_type, converted_json_path,
            annotated_json_path, evidence_json_path, rejected_json_path,
            annotation_log_path, highlight_summary_path, is_deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
        ON CONFLICT(document_id) DO UPDATE SET
            pdf_name = excluded.pdf_name,
            pdf_path = excluded.pdf_path,
            pdf_type = excluded.pdf_type,
            converted_json_path = excluded.converted_json_path,
            annotated_json_path = excluded.annotated_json_path,
            evidence_json_path = excluded.evidence_json_path,
            rejected_json_path = excluded.rejected_json_path,
            annotation_log_path = excluded.annotation_log_path,
            highlight_summary_path = excluded.highlight_summary_path,
            is_deleted = 0
    ''', (
        doc_key,
        filename,
        pdf_path.as_posix() if pdf_path else None,
        document_type,
        _path_if_exists(CONVERSION_OUTPUT_DIR / f"{doc_key}.json"),
        _path_if_exists(ANNOTATED_DIR / f"{doc_key}.json"),
        _path_if_exists(EVIDENCE_DIR / f"{doc_key}.json"),
        _path_if_exists(REJECTED_DIR / f"{doc_key}.json"),
        _path_if_exists(ANNOTATION_LOG_DIR / f"{doc_key}.log"),
        _path_if_exists(HIGHLIGHT_OUTPUT_DIR / doc_key / "highlighted_recommendations.json"),
    ))


def seed_database():
    """
    Reads the AI team's JSON output files and inserts them into the SQLite database.
    Safe to run on a fresh clone — creates tables automatically if they don't exist.
    WARNING: Wipes all existing annotations and doctor reviews before re-inserting.
    """
    if not ANNOTATED_DIR.exists():
        print(f"❌ Error: Directory '{ANNOTATED_DIR}' not found. Make sure you are running this script from the project root.")
        return

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    _ensure_tables(cursor)

    # Create default Admin if no users exist yet (does NOT wipe existing users)
    user_count = cursor.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        default_user = DEFAULT_ADMIN_USERNAME
        default_pw = DEFAULT_ADMIN_PASSWORD
        generated = not default_pw
        if generated:
            default_pw = secrets.token_urlsafe(18)
            print(
                "WARNING: DEFAULT_ADMIN_PASSWORD is not set. Generated a one-time "
                "password; copy it now or set DEFAULT_ADMIN_PASSWORD in .env."
            )
        cursor.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            (default_user, _hash_password(default_pw), "Admin")
        )
        print("=" * 55)
        print("  DEFAULT ADMIN ACCOUNT CREATED")
        print(f"  Username : {default_user}")
        print(f"  Password : {default_pw if generated else '(set in .env)'}")
        print("  Change this password before sharing the deployment!")
        print("=" * 55)

    # Clear existing data to avoid conflicts on re-run (full reset)
    # NOTE: users and app_settings are NOT wiped — only annotations and reviews
    cursor.execute("DELETE FROM ai_annotations")
    cursor.execute("DELETE FROM documents")
    cursor.execute("DELETE FROM doctor_reviews")
    cursor.execute("DELETE FROM pdf_documents")
    # Also wipe admin arbitrations — reseeded rules reuse the same ids, and a
    # stale resolution silently re-attaching to a new rule would corrupt the
    # persisted rag_status/final_data written below.
    try:
        cursor.execute("DELETE FROM conflict_resolutions")
    except sqlite3.OperationalError:
        pass  # table not created yet (main.py never ran) — nothing to wipe

    json_files = list(ANNOTATED_DIR.glob("*.json"))
    print(f"🔍 Found {len(json_files)} annotation file(s). Starting import...\n")

    for ann_file in json_files:
        doc_key = ann_file.stem  # e.g. '01_04'

        with open(ann_file, 'r', encoding='utf-8') as f:
            annotations = json.load(f)

        if not annotations:
            continue

        # Extract document metadata from the first record
        first_source = annotations[0].get("source", {})
        document_id = first_source.get("document_id", f"{doc_key}.pdf")
        document_type = first_source.get("document_type", "unknown")

        # Insert document metadata into the documents table
        cursor.execute('''
            INSERT INTO documents (id, filename, doc_type, status)
            VALUES (?, ?, ?, ?)
        ''', (doc_key, document_id, document_type, 'processed'))
        _insert_pdf_document(cursor, doc_key, document_id, document_type)

        # Load the matching evidence file to get bounding box coordinates
        evidence_file = EVIDENCE_DIR / f"{doc_key}.json"
        evidence_dict = {}
        if evidence_file.exists():
            with open(evidence_file, 'r', encoding='utf-8') as f:
                evidence_payload = json.load(f)
                evidence_dict = evidence_payload.get("evidence", {})

        # Insert each extracted rule into the ai_annotations table
        for rec in annotations:
            rec_id = rec.get("id")
            if not rec_id:
                continue

            # Build a globally unique ID across all documents: {doc_key}_{rec_id}
            unique_rec_id = f"{doc_key}_{rec_id}"

            rec_type = rec.get("recommendation", {}).get("type", "unspecified")

            # Look up bounding box evidence for this rule
            evidence_data = evidence_dict.get(rec_id, {})

            rec_json = json.dumps(rec, ensure_ascii=False)
            cursor.execute('''
                INSERT INTO ai_annotations (id, document_id, recommendation_type, annotation_data,
                                            evidence_data, rag_status, final_data, rag_updated_at,
                                            acceptance_level, confirmed_count)
                VALUES (?, ?, ?, ?, ?, 'eligible', ?, CURRENT_TIMESTAMP, 'default', 0)
            ''', (
                unique_rec_id,
                doc_key,
                rec_type,
                rec_json,
                json.dumps(evidence_data, ensure_ascii=False),
                rec_json  # fresh extraction = Default Acceptance, canonical = original AI text
            ))

        print(f"✅ Inserted {len(annotations)} rule(s) for document [{document_id}].")

    conn.commit()
    conn.close()
    print("\n🎉 Seeding complete! Database is ready.")

if __name__ == "__main__":
    seed_database()
