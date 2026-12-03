import os
import re
import json
import shutil
import sqlite3
import uuid
import time
import hashlib
import secrets
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request, Form, UploadFile, File, BackgroundTasks
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel

from app_config import (
    DB_FILE,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    SESSION_SECRET,
)

# ==========================================
# Application Configuration
# ==========================================
app = FastAPI(title="UKE Premedication Checklist Factory")

# Add SessionMiddleware with a secret key for login
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)

# Set up templates directory
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "uploads"
OUTPUTS_DIR = "outputs"
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Create directories if they do not exist
for directory in [UPLOAD_DIR, OUTPUTS_DIR, "annotated/evidence"]:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Mount directories for frontend access
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads") # Required for inspecting original PDF
app.mount("/annotated-evidence", StaticFiles(directory="annotated/evidence"), name="annotated_evidence") # Raw evidence JSON — read client-side to resolve page/bbox (see populatePageFilter in index.html)

# ==========================================
# Pydantic Models for API Requests
# ==========================================
class RevisionRequest(BaseModel):
    annotation_id: str
    action: str              # 'accept', 'refine', 'reject' (as per UI Spec)
    refined_data: Optional[str] = None

class NewAnnotationRequest(BaseModel):
    recommendation_type: str
    annotation_data: dict
    evidence_data: dict

class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str

class ChatQueryRequest(BaseModel):
    question: str
    chat_history: Optional[list[dict[str, str]]] = None
    conversation_id: Optional[str] = None

class CreateConversationRequest(BaseModel):
    pass

class AddMessageRequest(BaseModel):
    role: str
    content: str
    citations: Optional[list[dict]] = None

class SettingsRequest(BaseModel):
    consensus_n: int

class ConflictResolutionRequest(BaseModel):
    resolution: str            # 'accept' or 'reject'
    note: Optional[str] = None
    chosen_refiner_name: Optional[str] = None  # which refiner's version to use, when resolution='accept'

# ==========================================
# Password Helpers (PBKDF2-SHA256, stdlib only)
# ==========================================
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
    return f"pbkdf2$sha256$260000${salt}${dk.hex()}"

def verify_password(password: str, stored: str) -> bool:
    try:
        _, algo, iters, salt, dk_hex = stored.split("$")
        dk = hashlib.pbkdf2_hmac(algo, password.encode(), salt.encode(), int(iters))
        return secrets.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False

# ==========================================
# Step 1: SQLite Database Setup & Evolution
# ==========================================
def setup_database():
    """
    Creates tables for the Library (Documents), AI Annotations (JSON/Evidence), 
    Doctor Reviews, and Audit Logs. Includes schema evolution for soft deletes.
    """
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # 1. Documents Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,             
            filename TEXT,                   
            doc_type TEXT,                   
            upload_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'processed',
            is_deleted INTEGER DEFAULT 0
        )
    ''')

    # Graceful schema upgrade: Add is_deleted if it doesn't exist (for older DBs)
    try:
        cursor.execute("ALTER TABLE documents ADD COLUMN is_deleted INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass # Column already exists

    # 2. AI Annotations Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ai_annotations (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            recommendation_type TEXT,
            annotation_data TEXT,
            evidence_data TEXT,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        )
    ''')

    # Graceful schema upgrade: persisted RAG-facing state. The RAG system reads
    # ONLY the database (no UI/API), so per-rule eligibility and the canonical
    # rule content must live here, not just in request-time computations.
    #   rag_status:     'eligible' | 'excluded_rejected' | 'blocked_conflict' | 'blocked_versions'
    #   final_data:     canonical annotation JSON (admin-chosen edit > sole edit > original)
    #   final_source:   NULL = original AI text, else the refiner's username
    #   rag_updated_at: last recompute timestamp
    # Maintained by recompute_rag_state(); backfilled by recompute_all_rag_states().
    # acceptance_level/confirmed_count let RAG weight trust: 'default' =
    # implicit acceptance only (no human explicitly reviewed it), 'confirmed' =
    # at least one doctor explicitly accepted/refined it, or an Admin explicitly
    # ruled accept. confirmed_count = number of distinct reviewers whose
    # standing decision is accept or refine (the weighting signal).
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
            pass  # Column already exists

    # 3. Doctor Reviews Table (Per-Annotator Versioning)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS doctor_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotation_id TEXT,
            doctor_name TEXT,
            action TEXT,                     
            refined_data TEXT,               
            review_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (annotation_id) REFERENCES ai_annotations(id)
        )
    ''')

    # 3b. Conflict Resolutions Table (Admin Arbitration — overrides has_conflict/
    # meets_consensus for a rule without touching doctor_reviews; one resolution
    # per rule, UPSERTed on re-resolve)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conflict_resolutions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotation_id TEXT UNIQUE NOT NULL,
            resolved_by TEXT NOT NULL,
            resolution TEXT NOT NULL CHECK(resolution IN ('accept','reject')),
            note TEXT,
            resolved_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (annotation_id) REFERENCES ai_annotations(id)
        )
    ''')

    # Graceful schema upgrade: Add chosen_refiner_name for refinement-divergence
    # arbitration (which specific refiner's edit, if any, an Admin picked as
    # canonical; NULL means "use the original AI text").
    try:
        cursor.execute("ALTER TABLE conflict_resolutions ADD COLUMN chosen_refiner_name TEXT")
    except sqlite3.OperationalError:
        pass  # Column already exists

    # 4. Audit Logs Table (For System Tracking and Undo)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            username TEXT,
            action TEXT,
            target_id TEXT,
            details TEXT,
            can_undo INTEGER DEFAULT 1
        )
    ''')
    
    # 5. Users Table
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

    # 6. App Settings Table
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

    # 8. Chatbot conversations and messages.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            title TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (username) REFERENCES users(username)
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        )
    ''')

    conv_cols = {row[1] for row in cursor.execute("PRAGMA table_info(conversations)").fetchall()}
    if "title" not in conv_cols:
        cursor.execute("ALTER TABLE conversations ADD COLUMN title TEXT")

    msg_cols = {row[1] for row in cursor.execute("PRAGMA table_info(chat_messages)").fetchall()}
    if "citations" not in msg_cols:
        cursor.execute("ALTER TABLE chat_messages ADD COLUMN citations TEXT")

    # Database-level enforcement of the RAG contract — src/orchestrator.py
    # (owned by another team, intentionally never touched by this feature)
    # still inserts/deletes ai_annotations via its original plain statements
    # that know nothing about final_data/rag_status. Two triggers make the
    # guarantees hold regardless of which code path writes to this table:
    #
    # 1) Any INSERT that doesn't set final_data gets it copied from
    #    annotation_data atomically, in the SAME transaction as the insert —
    #    final_data is never NULL for RAG, with zero timing window.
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

    # 2) Any DELETE of an ai_annotations row cascades to its doctor_reviews
    #    and conflict_resolutions. Covers document reprocessing — the
    #    orchestrator deletes and reinserts a document's rules under the same
    #    ids, so old reviews would otherwise silently re-attach to different
    #    rule content — and manual-rule undo, without either caller needing
    #    to know about this cleanup.
    cursor.execute("DROP TRIGGER IF EXISTS ai_annotations_cleanup_dependents")
    cursor.execute('''
        CREATE TRIGGER ai_annotations_cleanup_dependents
        AFTER DELETE ON ai_annotations
        BEGIN
            DELETE FROM doctor_reviews WHERE annotation_id = OLD.id;
            DELETE FROM conflict_resolutions WHERE annotation_id = OLD.id;
        END
    ''')

    # RAG read contract as a database view — the RAG system reads ONLY the
    # database, so it can simply `SELECT * FROM rag_export_ready` instead of
    # duplicating the eligibility joins/filters. Dropped and recreated on every
    # startup so the definition always matches this code.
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

    # Seed default Admin if no users exist yet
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
            (default_user, hash_password(default_pw), "Admin")
        )
        print("=" * 55)
        print("  DEFAULT ADMIN ACCOUNT CREATED (first run only)")
        print(f"  Username : {default_user}")
        print(f"  Password : {default_pw if generated else '(set in .env)'}")
        print("  Change this password before sharing the deployment!")
        print("=" * 55)

    conn.commit()
    conn.close()

# Initialize the database when the server starts
setup_database()

# ==========================================
# Database Helper Functions
# ==========================================
def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def add_audit_log(conn, username: str, action: str, target_id: str, details: str, can_undo: int = 1):
    """Helper function to register system activity into the audit_logs table."""
    conn.execute('''
        INSERT INTO audit_logs (username, action, target_id, details, can_undo)
        VALUES (?, ?, ?, ?, ?)
    ''', (username, action, target_id, details, can_undo))

# ==========================================
# Routes: Authentication (Role-Based)
# ==========================================
@app.get("/")
async def read_root(request: Request):
    user = request.session.get("user")
    if user:
        return RedirectResponse(url="/dashboard")
    return templates.TemplateResponse("login.html", {"request": request})

@app.post("/login")
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...)
):
    conn = get_db_connection()
    row = conn.execute(
        "SELECT username, password_hash, role, is_active FROM users WHERE username = ?",
        (username,)
    ).fetchone()

    if not row or not verify_password(password, row["password_hash"]):
        conn.close()
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Invalid username or password."
        })

    if not row["is_active"]:
        conn.close()
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Your account has been deactivated. Contact the administrator."
        })

    request.session["user"] = row["username"]
    request.session["role"] = row["role"]

    conn.execute("UPDATE users SET last_active = CURRENT_TIMESTAMP WHERE username = ?", (username,))
    add_audit_log(conn, username, "login", "System", f"User logged in as {row['role']}.", can_undo=0)
    conn.commit()
    conn.close()
    return RedirectResponse(url="/dashboard", status_code=303)

@app.get("/logout")
async def logout(request: Request):
    user = request.session.get("user", "Unknown")
    if user != "Unknown":
        conn = get_db_connection()
        conn.execute("UPDATE users SET last_active = CURRENT_TIMESTAMP WHERE username = ?", (user,))
        add_audit_log(conn, user, "logout", "System", "User logged out.", can_undo=0)
        conn.commit()
        conn.close()

    request.session.clear()
    return RedirectResponse(url="/")

# ==========================================
# Routes: Dashboard & Library
# ==========================================
@app.get("/dashboard")
async def dashboard(request: Request):
    """
    Renders the main dashboard. It fetches the list of uploaded documents
    and sends them to the frontend to build the "Library" table.
    """
    user = request.session.get("user")
    role = request.session.get("role", "Normal User")
    
    if not user:
        return RedirectResponse(url="/")

    # Fetch ONLY documents that are NOT soft-deleted
    conn = get_db_connection()
    raw_docs = conn.execute("SELECT * FROM documents WHERE is_deleted = 0 ORDER BY upload_date DESC").fetchall()
    conn.close()

    documents = [
        {
            "id": doc["id"],
            "filename": doc["filename"],
            "doc_type": doc["doc_type"],
            "status": doc["status"],
            "upload_date": doc["upload_date"],
            "is_deleted": doc["is_deleted"],
            "pdf_available": os.path.isfile(os.path.join(UPLOAD_DIR, doc["filename"]))
        }
        for doc in raw_docs
    ]

    return templates.TemplateResponse("index.html", {
        "request": request,
        "username": user,
        "role": role,
        "documents": documents
    })

# ==========================================
# Routes: Document Management (Upload & Soft Delete)
# ==========================================
def process_pdf_background(doc_id: str, pdf_path: str, pdf_name: str, pdf_type: str):
    from src.orchestrator import (
        recover_document_from_checkpoint,
        run_upload_pipeline,
    )

    try:
        run_upload_pipeline(doc_id, pdf_path, pdf_name, pdf_type, db_file=DB_FILE)
    except Exception as pipeline_error:
        print(f"Pipeline failed for {doc_id}: {pipeline_error}")

        # A checkpoint is written only after annotation extraction, coordinate
        # quarantine, and final payload construction. Promote it directly into
        # JSON + SQLite instead of rerunning the PDF or the LLM.
        try:
            recovery = recover_document_from_checkpoint(doc_id, db_file=DB_FILE)
        except FileNotFoundError:
            recovery = None
        except Exception as recovery_error:
            recovery = None
            print(f"Checkpoint recovery failed for {doc_id}: {recovery_error}")

        if recovery is not None:
            print(
                f"Recovered {doc_id} from checkpoint: "
                f"annotations={recovery['inserted_annotations']}"
            )
            return

        # The orchestrator normally records this itself. This fallback also
        # covers failures before its database error handler was established.
        conn = get_db_connection()
        try:
            conn.execute(
                "UPDATE documents SET status = ? WHERE id = ?",
                ("failed", doc_id),
            )
            existing_failure = conn.execute(
                """
                SELECT 1 FROM audit_logs
                WHERE target_id = ? AND action = 'ai_process_failed'
                ORDER BY id DESC LIMIT 1
                """,
                (doc_id,),
            ).fetchone()
            if not existing_failure:
                add_audit_log(
                    conn,
                    "System API",
                    "ai_process_failed",
                    doc_id,
                    "".join(
                        traceback.format_exception(
                            type(pipeline_error),
                            pipeline_error,
                            pipeline_error.__traceback__,
                        )
                    ),
                    can_undo=0,
                )
            conn.commit()
        finally:
            conn.close()


@app.post("/api/documents/{doc_id}/recover-checkpoint")
async def recover_document_checkpoint(doc_id: str, request: Request):
    """Admin-only recovery that never renders or reprocesses the PDF."""
    user = request.session.get("user")
    role = request.session.get("role")
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    from src.orchestrator import recover_document_from_checkpoint

    try:
        result = recover_document_from_checkpoint(doc_id, db_file=DB_FILE)
    except FileNotFoundError:
        return JSONResponse(
            status_code=404,
            content={"error": "No recovery checkpoint exists for this document."},
        )
    except Exception as error:
        return JSONResponse(status_code=500, content={"error": str(error)})

    conn = get_db_connection()
    try:
        add_audit_log(
            conn,
            user,
            "recover_checkpoint",
            doc_id,
            f"Recovered {result['inserted_annotations']} annotations without rerunning extraction.",
            can_undo=0,
        )
        conn.commit()
    finally:
        conn.close()
    return JSONResponse(content=result)

@app.post("/upload-pdf")
async def upload_pdf(
    request: Request, 
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...), 
    doc_type: str = Form("guideline")
):
    """
    Handles PDF uploads from the UI, saves them, and logs them in the database.
    Restricted to Admin role only.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    
    # Check Role-Based Access
    if not user or role != "Admin":
        return RedirectResponse(url="/dashboard", status_code=303)

    # Strip directory components — blocks path traversal (e.g. ../../main.py)
    safe_name = os.path.basename(file.filename or "").strip()

    # Reject empty names and non-PDF extensions
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        return RedirectResponse(url="/dashboard", status_code=303)

    # Remove Windows-forbidden characters and any residual separators
    safe_name = re.sub(r'[<>:"/\\|?*]', '_', safe_name)

    # Reject non-PDF content types (browsers may send application/octet-stream for PDFs)
    allowed_types = {"application/pdf", "application/octet-stream", "binary/octet-stream"}
    if file.content_type and file.content_type not in allowed_types:
        return RedirectResponse(url="/dashboard", status_code=303)

    # Stream to disk with a 50 MB hard cap — prevents disk exhaustion
    MAX_UPLOAD_BYTES = 50 * 1024 * 1024
    file_path = os.path.join(UPLOAD_DIR, safe_name)
    total_bytes = 0
    try:
        with open(file_path, "wb") as buffer:
            while chunk := await file.read(65536):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    os.remove(file_path)
                    return RedirectResponse(url="/dashboard", status_code=303)
                buffer.write(chunk)
    except Exception:
        if os.path.exists(file_path):
            os.remove(file_path)
        return RedirectResponse(url="/dashboard", status_code=303)

    doc_id = os.path.splitext(safe_name)[0]

    # Insert into database with 'processing' status (Async workflow)
    conn = get_db_connection()
    conn.execute(
        "INSERT OR REPLACE INTO documents (id, filename, doc_type, status, is_deleted) VALUES (?, ?, ?, ?, 0)",
        (doc_id, safe_name, doc_type, 'processing')
    )
    add_audit_log(conn, user, "upload", doc_id, f"Uploaded {doc_type.upper()}: {safe_name}", can_undo=0)
    conn.commit()
    conn.close()

    # Trigger async extraction
    background_tasks.add_task(process_pdf_background, doc_id, file_path, safe_name, doc_type)

    return RedirectResponse(url="/dashboard", status_code=303)

@app.delete("/api/documents/{doc_id}")
async def soft_delete_document(doc_id: str, request: Request):
    """
    SOFT DELETE: Hides the document from the UI without erasing data from the database.
    Logs the action for potential Undo.
    """
    user = request.session.get("user")
    role = request.session.get("role")

    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Forbidden. Only Admins can delete documents."})
    
    conn = get_db_connection()
    try:
        conn.execute("UPDATE documents SET is_deleted = 1 WHERE id = ?", (doc_id,))
        conn.execute("UPDATE pdf_documents SET is_deleted = 1 WHERE document_id = ?", (doc_id,))
        add_audit_log(conn, user, "soft_delete", doc_id, "Document archived/hidden from Library.", can_undo=1)
        conn.commit()
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=500, content={"error": str(e)})
        
    conn.close()
    return JSONResponse(content={"status": "success", "message": "Document removed successfully."})

@app.get("/api/documents/{doc_id}/download-json")
async def download_document_json(doc_id: str, request: Request):
    """
    Allows downloading the exact generated annotation JSON for a document.
    """
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    doc = conn.execute("SELECT id FROM documents WHERE id = ? AND is_deleted = 0", (doc_id,)).fetchone()
    if not doc:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Document not found."})

    annotations = conn.execute("SELECT * FROM ai_annotations WHERE document_id = ?", (doc_id,)).fetchall()

    add_audit_log(conn, user, "download", doc_id, "Downloaded JSON schema.", can_undo=0)
    conn.commit()
    conn.close()
    
    result = []
    for ann in annotations:
        result.append({
            "id": ann["id"],
            "recommendation_type": ann["recommendation_type"],
            "annotation_data": json.loads(ann["annotation_data"]) if ann["annotation_data"] else {},
            "evidence_data": json.loads(ann["evidence_data"]) if ann["evidence_data"] else {}
        })
        
    return JSONResponse(
        content=result,
        headers={"Content-Disposition": f"attachment; filename={doc_id}_annotations.json"}
    )

# ==========================================
# Routes: API for Frontend (Highlighting & Data)
# ==========================================
@app.get("/api/documents/{doc_id}/annotations")
async def get_document_annotations(doc_id: str, request: Request):
    """
    This API endpoint is called by Javascript in the frontend.
    It returns all annotations for a specific document.
    """
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    doc = conn.execute("SELECT id FROM documents WHERE id = ? AND is_deleted = 0", (doc_id,)).fetchone()
    if not doc:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Document not found."})

    annotations = conn.execute(
        "SELECT * FROM ai_annotations WHERE document_id = ?",
        (doc_id,)
    ).fetchall()

    # Load this user's latest review per annotation (ORDER BY id DESC so first hit = latest)
    review_rows = conn.execute("""
        SELECT annotation_id, action, refined_data
        FROM doctor_reviews
        WHERE doctor_name = ?
          AND annotation_id IN (SELECT id FROM ai_annotations WHERE document_id = ?)
        ORDER BY id DESC
    """, (user, doc_id)).fetchall()
    conn.close()

    review_map = {}
    for r in review_rows:
        if r["annotation_id"] not in review_map:  # first (latest) wins
            review_map[r["annotation_id"]] = {"action": r["action"], "refined_data": r["refined_data"]}

    # Build rec_id → page_images map from the pre-generated highlight summary
    highlight_map = {}
    highlight_summary_path = os.path.join(OUTPUTS_DIR, "annotations_highlights", doc_id, "highlighted_recommendations.json")
    if os.path.isfile(highlight_summary_path):
        with open(highlight_summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        project_root_posix = PROJECT_ROOT.as_posix()
        for rec in summary.get("highlighted_recommendations", []):
            page_images = []
            for image_path in rec.get("page_images", []):
                normalized_path = image_path.replace("\\", "/")
                if normalized_path.startswith(project_root_posix + "/"):
                    normalized_path = normalized_path[len(project_root_posix) + 1:]
                page_images.append("/" + normalized_path.lstrip("/"))
            highlight_map[rec["id"]] = page_images

    result = []
    for ann in annotations:
        ann_id = ann["id"]
        original_rec_id = ann_id[len(doc_id) + 1:] if ann_id.startswith(doc_id + "_") else ann_id
        result.append({
            "id": ann_id,
            "recommendation_type": ann["recommendation_type"],
            "annotation_data": json.loads(ann["annotation_data"]) if ann["annotation_data"] else {},
            "evidence_data": json.loads(ann["evidence_data"]) if ann["evidence_data"] else {},
            "page_images": highlight_map.get(original_rec_id, []),
            "my_review": review_map.get(ann_id)
        })

    return JSONResponse(content={"annotations": result})

@app.post("/api/documents/{doc_id}/annotations/manual")
async def add_manual_annotation(doc_id: str, ann: NewAnnotationRequest, request: Request):
    """
    Allows medical experts to manually create an annotation using the predefined template.
    """
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    # Generate a unique ID for the manual annotation
    new_id = f"{doc_id}_manual_{uuid.uuid4().hex[:8]}"
    
    try:
        conn.execute('''
            INSERT INTO ai_annotations (id, document_id, recommendation_type, annotation_data, evidence_data)
            VALUES (?, ?, ?, ?, ?)
        ''', (new_id, doc_id, ann.recommendation_type, json.dumps(ann.annotation_data), json.dumps(ann.evidence_data)))
        
        add_audit_log(conn, user, "manual_add", new_id, f"Manually created {ann.recommendation_type} rule in {doc_id}.", can_undo=1)
        recompute_rag_state(conn, new_id)  # fresh rule -> Default Acceptance -> eligible
        conn.commit()
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=500, content={"error": str(e)})
        
    conn.close()
    return JSONResponse(content={"status": "success", "new_id": new_id})

# ==========================================
# Routes: Human-in-the-Loop Validation
# ==========================================
@app.post("/api/submit-revision")
async def submit_revision(revision: RevisionRequest, request: Request):
    """
    Receives validation actions (Accept/Refine/Reject) via AJAX from the UI
    and stores them in the doctor_reviews table.
    """
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    if revision.action not in {"accept", "refine", "reject"}:
        return JSONResponse(status_code=422, content={"error": "Invalid action. Must be accept, refine, or reject."})

    # A refine's content can become the exported/RAG-consumed final_data, so it
    # must be a well-formed JSON object — garbage here would otherwise flow
    # straight into rag_export_ready.
    if revision.action == "refine":
        try:
            parsed_refine = json.loads(revision.refined_data or "")
        except (TypeError, ValueError):
            parsed_refine = None
        if not isinstance(parsed_refine, dict):
            return JSONResponse(status_code=422, content={
                "error": "refine requires refined_data containing a valid JSON object."
            })

    conn = get_db_connection()
    try:
        # Reject reviews of unknown rules — otherwise orphan doctor_reviews rows
        # accumulate (SQLite FKs are not enforced here).
        if not conn.execute(
            "SELECT 1 FROM ai_annotations WHERE id = ?", (revision.annotation_id,)
        ).fetchone():
            conn.close()
            return JSONResponse(status_code=404, content={"error": "Annotation not found."})

        # Remove any previous decision by this user for this annotation, then insert fresh
        conn.execute(
            "DELETE FROM doctor_reviews WHERE annotation_id = ? AND doctor_name = ?",
            (revision.annotation_id, user)
        )
        conn.execute('''
            INSERT INTO doctor_reviews (annotation_id, doctor_name, action, refined_data)
            VALUES (?, ?, ?, ?)
        ''', (revision.annotation_id, user, revision.action, revision.refined_data))

        # Log the doctor's decision
        add_audit_log(conn, user, revision.action, revision.annotation_id, f"Doctor {revision.action}ed rule.", can_undo=1)
        recompute_rag_state(conn, revision.annotation_id)
        conn.commit()
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=500, content={"error": str(e)})
    
    conn.close()
    return JSONResponse(content={"status": "success", "message": f"Action '{revision.action}' saved successfully."})


@app.delete("/api/reviews/{annotation_id}")
async def delete_review(annotation_id: str, request: Request):
    """Removes the current user's review for a single annotation (called by the 'Change' button)."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    conn = get_db_connection()
    conn.execute(
        "DELETE FROM doctor_reviews WHERE annotation_id = ? AND doctor_name = ?",
        (annotation_id, user)
    )
    add_audit_log(conn, user, "reset_review", annotation_id, "Doctor reset their review decision.", can_undo=0)
    recompute_rag_state(conn, annotation_id)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success"})


def build_rule_label(ann_data: dict, ann_id: str) -> dict:
    """
    Builds a human-readable summary for a rule so the Team Reviews table can show
    what the rule is about instead of its raw ID.

    Returns:
      label   — one structured line: main action (drug + dose, or procedure/monitoring/
                other action) plus the key context (condition/population) and timing.
      summary — the German clinical narrative generated by the extraction pipeline
                (display.summary), falling back to the source text span.
    """
    def str_values(container: dict, key: str, limit: int) -> list:
        values = container.get(key) if isinstance(container, dict) else None
        if not isinstance(values, list):
            return []
        cleaned = [" ".join(str(v).split()) for v in values if v]
        return [v for v in cleaned if v][:limit]

    context = ann_data.get("context") if isinstance(ann_data.get("context"), dict) else {}
    actions = ann_data.get("actions") if isinstance(ann_data.get("actions"), dict) else {}
    source = ann_data.get("source") if isinstance(ann_data.get("source"), dict) else {}
    display = ann_data.get("display") if isinstance(ann_data.get("display"), dict) else {}

    # Main action: prefer drugs (with dose), then concrete clinical actions.
    main = ""
    drugs = str_values(actions, "drugs", 2)
    if drugs:
        main = ", ".join(drugs)
        doses = str_values(actions, "doses", 1)
        if doses:
            main += f" {doses[0]}"
    else:
        for key in ("procedures", "monitoring", "preparation_steps", "other_actions"):
            values = str_values(actions, key, 2)
            if values:
                main = ", ".join(values)
                break

    # Key context: most specific first.
    context_part = ""
    for key in ("conditions", "patient_population", "procedure"):
        values = str_values(context, key, 2)
        if values:
            context_part = ", ".join(values)
            break

    timing_part = ", ".join(str_values(ann_data, "timing", 2))

    parts = []
    if main:
        parts.append(main)
    if context_part and context_part != main:
        parts.append(f"bei {context_part}" if main else context_part)
    label = " — ".join(parts)
    if timing_part:
        label = f"{label} ({timing_part})" if label else timing_part

    text_span = " ".join(str(source.get("text_span", "")).split())
    if not label:
        label = text_span[:160] or ann_id

    summary = " ".join(str(display.get("summary", "")).split()) or text_span

    return {"label": label, "summary": summary}


def parse_refined_data(raw: str):
    """Doctor edits are stored as free-text JSON with no upstream validation
    (see /api/submit-revision); fall back to the raw string if it doesn't parse."""
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def get_consensus_n(conn) -> int:
    row = conn.execute("SELECT value FROM app_settings WHERE key = 'consensus_n'").fetchone()
    try:
        return int(row["value"]) if row else 2
    except (TypeError, ValueError):
        return 2


def compute_refinement_versions(reviews_for_ann: dict, original_data: dict) -> dict:
    """
    Looks only at reviewers whose latest action is 'refine' with non-empty
    refined_data. Groups their parsed content by structural equality. Content
    that structurally equals `original_data` is folded into the implicit
    "Original" candidate and does NOT count as a distinct edited version — a
    no-op refine (or two reviewers who happen to submit identical edits) is
    not a conflict. Same doctor refining twice needs no special handling:
    load_reviews_for_document already collapses to the latest row per doctor.

    Returns:
        has_refinement_conflict: True iff 2+ structurally distinct EDITED
            (non-original) versions exist among refiners.
        distinct_edit_count: 0, 1, or 2+.
        auto_version: parsed content to auto-use when distinct_edit_count == 1
            (None otherwise).
        candidates: [{"key": "original"|<first refiner name>, "label": str,
            "data": ..., "refiners": [name, ...]}, ...] — "original" always
            first and always present, one entry per distinct edited version.
    """
    original_key = json.dumps(original_data, sort_keys=True, default=str)
    groups = {}  # canonical_json_str -> {"data": parsed, "refiners": [names]}
    for name, r in sorted(reviews_for_ann.items()):
        if r["action"] != "refine" or not r["refined_data"]:
            continue
        parsed = parse_refined_data(r["refined_data"])
        if not isinstance(parsed, dict):
            # Malformed edit (unparseable/non-object JSON) — never a version
            # candidate and never canonical content; the refine still counts
            # as an accept vote, but content-wise the rule falls back to the
            # original AI text. New submissions are rejected upstream by
            # /api/submit-revision; this guards pre-existing rows.
            continue
        key = json.dumps(parsed, sort_keys=True, default=str)
        if key == original_key:
            continue
        groups.setdefault(key, {"data": parsed, "refiners": []})["refiners"].append(name)

    candidates = [{"key": "original", "label": "Original AI text", "data": original_data, "refiners": []}]
    for g in groups.values():
        g["refiners"].sort()
        candidates.append({
            "key": g["refiners"][0],
            "label": " & ".join(g["refiners"]),
            "data": g["data"],
            "refiners": g["refiners"],
        })

    distinct_edit_count = len(groups)
    return {
        "has_refinement_conflict": distinct_edit_count >= 2,
        "distinct_edit_count": distinct_edit_count,
        "auto_version": next(iter(groups.values()))["data"] if distinct_edit_count == 1 else None,
        "candidates": candidates,
    }


# Sentinel stored in conflict_resolutions.chosen_refiner_name when the Admin
# explicitly picked the ORIGINAL AI text in Compare Versions. Distinguishes
# "original was deliberately chosen" from NULL = "no version decision was made"
# (majority vote / plain accept arbitration) — without this, edits submitted
# AFTER such a ruling would silently export the original despite an unresolved
# version conflict.
ORIGINAL_VERSION_SENTINEL = "__original__"


def resolve_canonical_annotation_data(original_data: dict, reviews_for_ann: dict,
                                       ref_info: dict, admin_resolution: Optional[dict]) -> tuple:
    """
    Picks the annotation_data to export for an eligible rule.
    Admin's explicit version choice always wins (a refiner's edit, or the
    ORIGINAL_VERSION_SENTINEL for the original text); else exactly one
    distinct edit auto-applies; else the original AI text (safe default).
    Returns (data, source) where source is None (original) or a doctor name.
    """
    chosen = (admin_resolution or {}).get("chosen_refiner_name")
    if chosen == ORIGINAL_VERSION_SENTINEL:
        return original_data, None
    if chosen:
        rev = reviews_for_ann.get(chosen)
        if rev and rev.get("refined_data"):
            parsed = parse_refined_data(rev["refined_data"])
            if isinstance(parsed, dict):  # never export a malformed edit as canonical
                return parsed, chosen
    if ref_info["distinct_edit_count"] == 1:
        source = next(c["key"] for c in ref_info["candidates"] if c["key"] != "original")
        return ref_info["auto_version"], source
    return original_data, None


def consensus_status(reviews_for_ann: dict, consensus_n: int, resolution: Optional[str] = None,
                      has_refinement_conflict: bool = False) -> dict:
    """
    A rule is export-ready when at least `consensus_n` distinct reviewers accepted
    or refined it, nobody rejected it, and refiners don't disagree on content.
    A single reject, or 2+ structurally distinct refine edits, always blocks
    consensus — conflicts must be resolved by hand.

    If an Admin has arbitrated this rule (`resolution` passed in from
    conflict_resolutions), that ruling is authoritative: it short-circuits the raw
    vote tally entirely rather than requiring the accepted_count to also clear
    consensus_n — that's the whole point of arbitration overriding a vote count.
    """
    actions = [v["action"] for v in reviews_for_ann.values()]
    has_conflict = "accept" in actions and "reject" in actions
    accepted_count = sum(1 for a in actions if a in ("accept", "refine"))
    if resolution is not None:
        return {
            "has_conflict": False,
            "accepted_count": accepted_count,
            "meets_consensus": resolution == "accept",
            "admin_resolved": True,
        }
    return {
        "has_conflict": has_conflict,
        "accepted_count": accepted_count,
        "meets_consensus": not has_conflict and not has_refinement_conflict and accepted_count >= consensus_n,
        "admin_resolved": False,
    }


def load_reviews_for_document(conn, doc_id: str) -> dict:
    """Latest review per (annotation_id, doctor_name) — ORDER BY id DESC, first hit wins."""
    review_rows = conn.execute("""
        SELECT annotation_id, doctor_name, action, refined_data, review_date
        FROM doctor_reviews
        WHERE annotation_id IN (SELECT id FROM ai_annotations WHERE document_id = ?)
        ORDER BY id DESC
    """, (doc_id,)).fetchall()

    review_map = {}
    for r in review_rows:
        ann_id = r["annotation_id"]
        if ann_id not in review_map:
            review_map[ann_id] = {}
        if r["doctor_name"] not in review_map[ann_id]:  # latest wins
            review_map[ann_id][r["doctor_name"]] = {
                "action": r["action"],
                "refined_data": r["refined_data"],
                "review_date": r["review_date"]
            }
    return review_map


def load_conflict_resolutions(conn, doc_id: str) -> dict:
    """Admin arbitration rulings for this document's rules, keyed by annotation_id."""
    rows = conn.execute("""
        SELECT annotation_id, resolved_by, resolution, note, resolved_at, chosen_refiner_name
        FROM conflict_resolutions
        WHERE annotation_id IN (SELECT id FROM ai_annotations WHERE document_id = ?)
    """, (doc_id,)).fetchall()
    return {
        r["annotation_id"]: {
            "resolved_by": r["resolved_by"],
            "resolution": r["resolution"],
            "note": r["note"],
            "resolved_at": r["resolved_at"],
            "chosen_refiner_name": r["chosen_refiner_name"],
        } for r in rows
    }


def load_reviews_for_annotation(conn, ann_id: str) -> dict:
    """Latest review per doctor for one annotation — same latest-wins rule as
    load_reviews_for_document, scoped to a single rule."""
    rows = conn.execute("""
        SELECT doctor_name, action, refined_data, review_date
        FROM doctor_reviews
        WHERE annotation_id = ?
        ORDER BY id DESC
    """, (ann_id,)).fetchall()
    result = {}
    for r in rows:
        if r["doctor_name"] not in result:  # latest wins
            result[r["doctor_name"]] = {
                "action": r["action"],
                "refined_data": r["refined_data"],
                "review_date": r["review_date"],
            }
    return result


def rule_eligibility(reviews_for_ann: dict, ref_info: dict,
                     resolution_row: Optional[dict]) -> str:
    """
    Single source of truth for export/RAG eligibility, under implicit
    ("Default") acceptance: an unreviewed rule counts as accepted.

    Returns one of the rag_status values:
      'eligible'          — exportable and RAG-consumable
      'excluded_rejected' — rejected (explicit rejects, no accepts) or admin ruled reject
      'blocked_conflict'  — unresolved explicit accept-vs-reject vote conflict
      'blocked_versions'  — 2+ structurally distinct refined edits, no admin-picked version

    An admin resolution (manual arbitration, Compare Versions pick, or Majority
    Vote) is authoritative for the vote question. The VERSION question is only
    settled by an explicit choice (chosen_refiner_name: a refiner's name, or
    ORIGINAL_VERSION_SENTINEL for the original text) — so divergent edits
    submitted AFTER a vote-only accept ruling re-block the rule instead of
    silently exporting the original. The consensus_n setting is intentionally
    NOT consulted here — it is an informational metric, not an export gate.
    """
    resolution = (resolution_row or {}).get("resolution")
    chosen = (resolution_row or {}).get("chosen_refiner_name")
    if resolution == "reject":
        return "excluded_rejected"
    if resolution == "accept":
        if ref_info["has_refinement_conflict"]:
            # The version choice must still RESOLVE: either the explicit
            # original-text pick, or a refiner whose refine (with content) is
            # still standing. A chosen refiner who later reset or changed
            # their review leaves the version question open again.
            chosen_rev = reviews_for_ann.get(chosen) if chosen else None
            chosen_valid = chosen == ORIGINAL_VERSION_SENTINEL or (
                chosen_rev is not None
                and chosen_rev.get("action") == "refine"
                and chosen_rev.get("refined_data")
            )
            if not chosen_valid:
                return "blocked_versions"
        return "eligible"

    actions = [v["action"] for v in reviews_for_ann.values()]
    accepts = sum(1 for a in actions if a in ("accept", "refine"))
    rejects = sum(1 for a in actions if a == "reject")
    if accepts > 0 and rejects > 0:
        return "blocked_conflict"
    if rejects > 0:
        return "excluded_rejected"
    if ref_info["has_refinement_conflict"]:
        return "blocked_versions"
    return "eligible"


def apply_rag_state(conn, ann_id: str, ann_data: dict, reviews_for_ann: dict,
                    resolution_row: Optional[dict]) -> str:
    """Computes and persists rag_status/final_data/final_source plus the trust
    signal (acceptance_level/confirmed_count) for one rule. Caller commits.
    Returns the computed rag_status."""
    ref_info = compute_refinement_versions(reviews_for_ann, ann_data)
    status = rule_eligibility(reviews_for_ann, ref_info, resolution_row)
    canonical_data, canonical_source = resolve_canonical_annotation_data(
        ann_data, reviews_for_ann, ref_info, resolution_row
    )
    # Trust signal for RAG weighting: how many humans explicitly stand behind
    # this rule. confirmed_count = distinct reviewers whose standing decision
    # is accept or refine. An explicit Admin accept ruling also counts as
    # human confirmation even when no reviewer vote is standing.
    confirmed_count = sum(
        1 for r in reviews_for_ann.values() if r["action"] in ("accept", "refine")
    )
    admin_accepted = (resolution_row or {}).get("resolution") == "accept"
    acceptance_level = "confirmed" if (confirmed_count > 0 or admin_accepted) else "default"
    conn.execute("""
        UPDATE ai_annotations
        SET rag_status = ?, final_data = ?, final_source = ?,
            acceptance_level = ?, confirmed_count = ?, rag_updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
    """, (status, json.dumps(canonical_data, ensure_ascii=False, default=str), canonical_source,
          acceptance_level, confirmed_count, ann_id))
    return status


def recompute_rag_state(conn, ann_id: str) -> Optional[str]:
    """Recomputes persisted RAG state for one rule. Call after any mutation of
    doctor_reviews or conflict_resolutions touching this rule. Caller commits."""
    ann = conn.execute(
        "SELECT id, annotation_data FROM ai_annotations WHERE id = ?", (ann_id,)
    ).fetchone()
    if not ann:
        return None
    reviews_for_ann = load_reviews_for_annotation(conn, ann_id)
    res = conn.execute(
        "SELECT resolution, chosen_refiner_name FROM conflict_resolutions WHERE annotation_id = ?",
        (ann_id,)
    ).fetchone()
    ann_data = json.loads(ann["annotation_data"]) if ann["annotation_data"] else {}
    return apply_rag_state(conn, ann_id, ann_data, reviews_for_ann, dict(res) if res else None)


def recompute_all_rag_states(conn=None) -> int:
    """Backfills/refreshes persisted RAG state for every annotation. Runs at
    startup (cheap: one pass over ai_annotations) so the columns are always
    consistent even after external writes (seeder, orchestrator, manual SQL)."""
    own_conn = conn is None
    if own_conn:
        conn = get_db_connection()
    updated = 0
    try:
        doc_ids = [r["document_id"] for r in conn.execute(
            "SELECT DISTINCT document_id FROM ai_annotations"
        ).fetchall()]
        for doc_id in doc_ids:
            review_map = load_reviews_for_document(conn, doc_id)
            resolutions = load_conflict_resolutions(conn, doc_id)
            anns = conn.execute(
                "SELECT id, annotation_data FROM ai_annotations WHERE document_id = ?",
                (doc_id,)
            ).fetchall()
            for ann in anns:
                ann_data = json.loads(ann["annotation_data"]) if ann["annotation_data"] else {}
                apply_rag_state(
                    conn, ann["id"], ann_data,
                    review_map.get(ann["id"], {}),
                    resolutions.get(ann["id"]),
                )
                updated += 1
        conn.commit()
    finally:
        if own_conn:
            conn.close()
    return updated


@app.get("/api/documents/{doc_id}/all-reviews")
async def get_all_reviews(doc_id: str, request: Request):
    """
    Admin-only: returns every doctor's current review decision for each annotation
    in a document, plus per-rule consensus-export readiness. Used by the Team
    Review Overview tab.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    doc = conn.execute(
        "SELECT id FROM documents WHERE id = ? AND is_deleted = 0", (doc_id,)
    ).fetchone()
    if not doc:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Document not found."})

    annotations = conn.execute(
        "SELECT id, recommendation_type, annotation_data FROM ai_annotations WHERE document_id = ?",
        (doc_id,)
    ).fetchall()
    consensus_n = get_consensus_n(conn)
    review_map = load_reviews_for_document(conn, doc_id)
    resolutions = load_conflict_resolutions(conn, doc_id)
    all_reviewers = sorted({name for reviews in review_map.values() for name in reviews})
    conn.close()

    result = []
    for ann in annotations:
        ann_id = ann["id"]
        ann_data = json.loads(ann["annotation_data"]) if ann["annotation_data"] else {}
        reviews_for_ann = review_map.get(ann_id, {})
        resolution_row = resolutions.get(ann_id)
        ref_info = compute_refinement_versions(reviews_for_ann, ann_data)
        resolution = resolution_row.get("resolution") if resolution_row else None
        raw_status = consensus_status(reviews_for_ann, consensus_n)  # raw votes for display counts
        rag_status = rule_eligibility(reviews_for_ann, ref_info, resolution_row)
        rule_label = build_rule_label(ann_data, ann_id)

        result.append({
            "id": ann_id,
            "recommendation_type": ann["recommendation_type"],
            "label": rule_label["label"],
            "summary": rule_label["summary"],
            "reviews": reviews_for_ann,
            "has_conflict": raw_status["has_conflict"] and resolution is None,
            "has_refinement_conflict": ref_info["has_refinement_conflict"] and resolution_row is None,
            "refinement_candidates": ref_info["candidates"] if len(ref_info["candidates"]) > 1 else [],
            "has_any_review": len(reviews_for_ann) > 0,
            "accepted_count": raw_status["accepted_count"],
            # Under implicit acceptance, export readiness == RAG eligibility.
            # Field name kept for frontend backward compatibility.
            "meets_consensus": rag_status == "eligible",
            "rag_status": rag_status,
            "admin_resolution": resolution_row,
        })

    reviewed_count = sum(1 for r in result if r["has_any_review"])
    conflict_count = sum(1 for r in result if r["has_conflict"] or r["has_refinement_conflict"])
    consensus_ready_count = sum(1 for r in result if r["meets_consensus"])

    return JSONResponse(content={
        "reviewers": all_reviewers,
        "annotations": result,
        "summary": {
            "total": len(result),
            "reviewed_at_least_once": reviewed_count,
            "not_reviewed": len(result) - reviewed_count,
            "conflicts": conflict_count,
            "consensus_n": consensus_n,
            "consensus_ready": consensus_ready_count,
        }
    })


@app.get("/api/documents/{doc_id}/export-consensus")
async def export_document_consensus(doc_id: str, request: Request):
    """
    Admin-only: exports every export-eligible rule in this document under
    implicit acceptance — a rule qualifies unless it is rejected, has an
    unresolved vote conflict, or has 2+ distinct refined edits with no
    admin-picked version (see rule_eligibility). Eligibility is recomputed
    server-side rather than trusting the client, so the export always matches
    the current review state. consensus_threshold is included for backward
    compatibility but no longer gates the export.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    doc = conn.execute(
        "SELECT id FROM documents WHERE id = ? AND is_deleted = 0", (doc_id,)
    ).fetchone()
    if not doc:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Document not found."})

    annotations = conn.execute(
        "SELECT id, recommendation_type, annotation_data FROM ai_annotations WHERE document_id = ?",
        (doc_id,)
    ).fetchall()
    consensus_n = get_consensus_n(conn)
    review_map = load_reviews_for_document(conn, doc_id)
    resolutions = load_conflict_resolutions(conn, doc_id)

    qualifying = []
    for ann in annotations:
        ann_id = ann["id"]
        reviews_for_ann = review_map.get(ann_id, {})
        resolution_row = resolutions.get(ann_id)
        ann_data = json.loads(ann["annotation_data"]) if ann["annotation_data"] else {}
        ref_info = compute_refinement_versions(reviews_for_ann, ann_data)
        rag_status = rule_eligibility(reviews_for_ann, ref_info, resolution_row)
        if rag_status != "eligible":
            continue
        canonical_data, canonical_source = resolve_canonical_annotation_data(
            ann_data, reviews_for_ann, ref_info, resolution_row
        )
        qualifying.append({
            "id": ann_id,
            "recommendation_type": ann["recommendation_type"],
            "annotation_data": canonical_data,
            "canonical_source": canonical_source,
            "rag_status": rag_status,
            "accepted_by": sorted(
                name for name, r in reviews_for_ann.items() if r["action"] in ("accept", "refine")
            ),
            "refinements": {
                name: parse_refined_data(r["refined_data"])
                for name, r in reviews_for_ann.items()
                if r["action"] == "refine" and r["refined_data"]
            },
            "admin_resolution": resolution_row,
        })

    add_audit_log(
        conn, user, "consensus_export", doc_id,
        f"Exported {len(qualifying)} consensus-ready rule(s) at threshold N={consensus_n}.",
        can_undo=0,
    )
    conn.commit()
    conn.close()

    payload = {
        "document_id": doc_id,
        "exported_by": user,
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "consensus_threshold": consensus_n,
        "rule_count": len(qualifying),
        "rules": qualifying,
    }
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f"attachment; filename={doc_id}_consensus_checklist.json"}
    )


@app.post("/api/documents/{doc_id}/annotations/{ann_id}/resolve-conflict")
async def resolve_conflict(doc_id: str, ann_id: str, body: ConflictResolutionRequest, request: Request):
    """
    Admin-only: arbitrates a conflicted rule — either an accept/reject vote
    conflict, a refinement-content conflict (2+ reviewers submitted different
    edits), or both — by recording an authoritative ruling in
    conflict_resolutions. Non-destructive — every reviewer's original vote in
    doctor_reviews is left untouched; the resolution just supersedes the vote
    tally (and, if chosen_refiner_name is set, the exported content) for this rule.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})
    if body.resolution not in ("accept", "reject"):
        return JSONResponse(status_code=422, content={"error": "resolution must be 'accept' or 'reject'."})

    conn = get_db_connection()
    ann = conn.execute(
        "SELECT id, annotation_data FROM ai_annotations WHERE id = ? AND document_id = ?", (ann_id, doc_id)
    ).fetchone()
    if not ann:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Rule not found in this document."})

    review_map = load_reviews_for_document(conn, doc_id)
    reviews_for_ann = review_map.get(ann_id, {})

    chosen_refiner_name = body.chosen_refiner_name or None
    if chosen_refiner_name:
        if body.resolution != "accept":
            conn.close()
            return JSONResponse(status_code=422, content={"error": "chosen_refiner_name only applies when resolution is 'accept'."})
        # ORIGINAL_VERSION_SENTINEL = the Admin explicitly picked the original AI
        # text in Compare Versions — a real version decision, unlike NULL.
        if chosen_refiner_name != ORIGINAL_VERSION_SENTINEL:
            rev = reviews_for_ann.get(chosen_refiner_name)
            if not rev or rev["action"] != "refine" or not rev["refined_data"]:
                conn.close()
                return JSONResponse(status_code=422, content={"error": f"'{chosen_refiner_name}' has no refine on this rule."})

    conn.execute('''
        INSERT INTO conflict_resolutions (annotation_id, resolved_by, resolution, note, chosen_refiner_name)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(annotation_id) DO UPDATE SET
            resolved_by = excluded.resolved_by,
            resolution  = excluded.resolution,
            note        = excluded.note,
            chosen_refiner_name = excluded.chosen_refiner_name,
            resolved_at = CURRENT_TIMESTAMP
    ''', (ann_id, user, body.resolution, body.note, chosen_refiner_name))
    details = f"Admin resolved conflict as '{body.resolution}'."
    if chosen_refiner_name == ORIGINAL_VERSION_SENTINEL:
        details += " Keeping the original AI text."
    elif chosen_refiner_name:
        details += f" Using {chosen_refiner_name}'s edit."
    if body.note:
        details += f" Note: {body.note}"
    add_audit_log(conn, user, "admin_resolve_conflict", ann_id, details, can_undo=0)
    recompute_rag_state(conn, ann_id)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success", "message": f"Conflict resolved as '{body.resolution}'."})


@app.post("/api/documents/{doc_id}/annotations/{ann_id}/unresolve-conflict")
async def unresolve_conflict(doc_id: str, ann_id: str, request: Request):
    """Admin-only: removes an arbitration ruling, reverting the rule to its raw conflict state."""
    user = request.session.get("user")
    role = request.session.get("role")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    conn.execute("DELETE FROM conflict_resolutions WHERE annotation_id = ?", (ann_id,))
    add_audit_log(conn, user, "admin_unresolve_conflict", ann_id, "Admin reverted rule to raw conflict state.", can_undo=0)
    recompute_rag_state(conn, ann_id)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success", "message": "Resolution removed; rule reverted to conflict state."})


@app.post("/api/documents/{doc_id}/annotations/{ann_id}/majority-vote")
async def majority_vote(doc_id: str, ann_id: str, request: Request):
    """
    Admin-only: resolves a vote conflict (explicit accepts vs rejects) by the
    majority of the recorded votes. Accepts = accept + refine; higher count
    wins; an exact tie resolves as Accept. The result is stored in
    conflict_resolutions (same non-destructive mechanism as manual arbitration)
    so it persists to the database for RAG.

    Refused when the rule also has a refinement-content conflict — a majority
    of accept votes cannot pick WHICH edit is correct, so the admin must use
    Compare Versions (resolve-conflict with chosen_refiner_name) instead.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    ann = conn.execute(
        "SELECT id, annotation_data FROM ai_annotations WHERE id = ? AND document_id = ?", (ann_id, doc_id)
    ).fetchone()
    if not ann:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Rule not found in this document."})

    reviews_for_ann = load_reviews_for_annotation(conn, ann_id)
    actions = [v["action"] for v in reviews_for_ann.values()]
    accepts = sum(1 for a in actions if a in ("accept", "refine"))
    rejects = sum(1 for a in actions if a == "reject")
    if accepts == 0 or rejects == 0:
        conn.close()
        return JSONResponse(status_code=400, content={"error": "This rule has no accept-vs-reject vote conflict to resolve."})

    ann_data = json.loads(ann["annotation_data"]) if ann["annotation_data"] else {}
    ref_info = compute_refinement_versions(reviews_for_ann, ann_data)
    if ref_info["has_refinement_conflict"]:
        conn.close()
        return JSONResponse(status_code=400, content={
            "error": "This rule also has conflicting edits. Use 'Review & Resolve' to pick a version instead."
        })

    resolution = "accept" if accepts >= rejects else "reject"  # tie -> accept
    note = f"Majority vote: {accepts} accept / {rejects} reject."
    conn.execute('''
        INSERT INTO conflict_resolutions (annotation_id, resolved_by, resolution, note, chosen_refiner_name)
        VALUES (?, ?, ?, ?, NULL)
        ON CONFLICT(annotation_id) DO UPDATE SET
            resolved_by = excluded.resolved_by,
            resolution  = excluded.resolution,
            note        = excluded.note,
            chosen_refiner_name = excluded.chosen_refiner_name,
            resolved_at = CURRENT_TIMESTAMP
    ''', (ann_id, user, resolution, note))
    add_audit_log(conn, user, "admin_majority_vote", ann_id,
                  f"Admin applied majority vote: resolved as '{resolution}' ({accepts} accept / {rejects} reject).",
                  can_undo=0)
    recompute_rag_state(conn, ann_id)
    conn.commit()
    conn.close()
    return JSONResponse(content={
        "status": "success",
        "resolution": resolution,
        "accepts": accepts,
        "rejects": rejects,
        "message": f"Majority vote resolved as '{resolution}' ({accepts} accept / {rejects} reject).",
    })


# ==========================================
# Routes: User Management (Admin Only)
# ==========================================

@app.get("/admin/users")
async def list_users(request: Request):
    user = request.session.get("user")
    role = request.session.get("role")
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    rows = conn.execute("""
        SELECT u.username, u.role, u.is_active, u.created_at, u.last_active,
               COUNT(dr.id)                                          AS total_reviews,
               SUM(CASE WHEN dr.action = 'accept' THEN 1 ELSE 0 END) AS accepted,
               SUM(CASE WHEN dr.action = 'reject' THEN 1 ELSE 0 END) AS rejected,
               SUM(CASE WHEN dr.action = 'refine' THEN 1 ELSE 0 END) AS refined
        FROM users u
        LEFT JOIN doctor_reviews dr ON dr.doctor_name = u.username
        GROUP BY u.id
        ORDER BY u.created_at
    """).fetchall()
    conn.close()

    return JSONResponse(content={"users": [dict(r) for r in rows]})


@app.post("/admin/users")
async def create_user(request: Request, body: CreateUserRequest):
    admin = request.session.get("user")
    role  = request.session.get("role")
    if not admin or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    if not body.username.strip():
        return JSONResponse(status_code=422, content={"error": "Username cannot be empty."})
    if len(body.password) < 6:
        return JSONResponse(status_code=422, content={"error": "Password must be at least 6 characters."})
    if body.role not in ("Admin", "Normal User"):
        return JSONResponse(status_code=422, content={"error": "Invalid role."})

    conn = get_db_connection()
    if conn.execute("SELECT 1 FROM users WHERE username = ?", (body.username,)).fetchone():
        conn.close()
        return JSONResponse(status_code=409, content={"error": "Username already exists."})

    conn.execute(
        "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
        (body.username, hash_password(body.password), body.role)
    )
    add_audit_log(conn, admin, "create_user", body.username,
                  f"Admin created user '{body.username}' with role '{body.role}'.", can_undo=0)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success", "username": body.username})


@app.put("/admin/users/{username}/toggle")
async def toggle_user(username: str, request: Request):
    admin = request.session.get("user")
    role  = request.session.get("role")
    if not admin or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})
    if username == admin:
        return JSONResponse(status_code=400, content={"error": "Cannot deactivate your own account."})

    conn = get_db_connection()
    row = conn.execute("SELECT is_active FROM users WHERE username = ?", (username,)).fetchone()
    if not row:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "User not found."})

    new_state = 0 if row["is_active"] else 1
    conn.execute("UPDATE users SET is_active = ? WHERE username = ?", (new_state, username))
    label = "activated" if new_state else "deactivated"
    add_audit_log(conn, admin, f"user_{label}", username,
                  f"Admin {label} user '{username}'.", can_undo=0)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success", "is_active": new_state})


# ==========================================
# Routes: App Settings (Admin Only)
# ==========================================

@app.get("/api/settings")
async def get_settings(request: Request):
    user = request.session.get("user")
    role = request.session.get("role")
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    conn = get_db_connection()
    rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    conn.close()
    return JSONResponse(content={r["key"]: r["value"] for r in rows})


@app.put("/api/settings")
async def update_settings(request: Request, body: SettingsRequest):
    user = request.session.get("user")
    role = request.session.get("role")
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})
    if not (1 <= body.consensus_n <= 20):
        return JSONResponse(status_code=422, content={"error": "N must be between 1 and 20."})

    conn = get_db_connection()
    conn.execute("""
        INSERT INTO app_settings (key, value, updated_at, updated_by) VALUES ('consensus_n', ?, CURRENT_TIMESTAMP, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                       updated_at = excluded.updated_at,
                                       updated_by = excluded.updated_by
    """, (str(body.consensus_n), user))
    add_audit_log(conn, user, "update_settings", "app_settings",
                  f"Admin set consensus_n to {body.consensus_n}.", can_undo=0)
    conn.commit()
    conn.close()
    return JSONResponse(content={"status": "success", "consensus_n": body.consensus_n})


@app.get("/export")
async def export_checklist(request: Request):
    """
    Generates a downloadable text file containing ONLY the Accepted/Refined rules.
    """
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    conn = get_db_connection()
    # Fetch rules that the CURRENT doctor accepted or refined, excluding soft-deleted documents
    reviews = conn.execute('''
        SELECT r.annotation_id, r.action, r.refined_data, a.annotation_data
        FROM doctor_reviews r
        JOIN ai_annotations a ON r.annotation_id = a.id
        JOIN documents d ON d.id = a.document_id AND d.is_deleted = 0
        WHERE r.doctor_name = ? AND r.action IN ('accept', 'refine')
    ''', (user,)).fetchall()
    
    add_audit_log(conn, user, "export", "System", "Exported final checklist.", can_undo=0)
    conn.commit()
    conn.close()

    content = f"UKE PREMEDICATION FINAL CHECKLIST\n"
    content += f"Validated by: Dr. {user}\n"
    content += f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
    content += "="*50 + "\n\n"

    if not reviews:
        content += "No rules have been validated yet.\n"
    else:
        for i, row in enumerate(reviews, 1):
            ann_data = json.loads(row['annotation_data'])
            rec_type = ann_data.get('recommendation', {}).get('type', 'N/A')
            
            content += f"Rule #{i} ({rec_type.upper()}):\n"
            
            # If refined, show the doctor's manual edit, otherwise show the original AI output
            if row['action'] == 'refine' and row['refined_data']:
                content += f"  - REFINED JSON SCHEMA:\n{row['refined_data']}\n\n"
            else:
                content += f"  - VALIDATED JSON SCHEMA:\n{json.dumps(ann_data, indent=2)}\n\n"

    return PlainTextResponse(
        content, 
        headers={"Content-Disposition": f"attachment; filename=UKE_Checklist_Validated.txt"}
    )

# ==========================================
# Routes: System Logs & Undo Engine (Admin Only)
# ==========================================
@app.get("/api/logs")
async def get_system_logs(request: Request):
    """Fetches the latest audit logs for the Admin dashboard."""
    user = request.session.get("user")
    role = request.session.get("role")
    
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Forbidden."})
        
    conn = get_db_connection()
    logs = conn.execute("SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT 100").fetchall()
    conn.close()
    
    result = [dict(log) for log in logs]
    return JSONResponse(content={"logs": result})

# ==========================================
# Routes: Clinical Chatbot (Query + Reindex)
# ==========================================
@app.post("/api/chat/query")
async def chat_query(body: ChatQueryRequest, request: Request):
    """Answer a clinical question using RAG-approved annotations only."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conversation_id = body.conversation_id
    conn = get_db_connection()

    if not conversation_id:
        conversation_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO conversations (id, username, title, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
            (conversation_id, user, None),
        )
        conn.commit()
    else:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND username = ?",
            (conversation_id, user),
        ).fetchone()
        if not conv:
            conn.close()
            return JSONResponse(status_code=404, content={"error": "Conversation not found."})

    conn.execute(
        "INSERT INTO chat_messages (conversation_id, role, content) VALUES (?, 'user', ?)",
        (conversation_id, body.question),
    )

    title_row = conn.execute(
        "SELECT title FROM conversations WHERE id = ?", (conversation_id,)
    ).fetchone()
    if title_row and not title_row["title"]:
        conn.execute(
            "UPDATE conversations SET title = ? WHERE id = ?",
            (body.question.strip()[:80], conversation_id),
        )

    conn.execute(
        "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (conversation_id,),
    )
    conn.commit()
    conn.close()

    try:
        from src.chatbot.tracing import new_trace

        trace = new_trace(conversation_id=conversation_id, username=user)
        result = _run_chat_query(
            question=body.question,
            chat_history=body.chat_history,
            trace=trace,
        )
        result["trace_id"] = trace.trace_id

        conn = get_db_connection()
        citations_json = json.dumps(result.get("citations", [])) if result.get("citations") else None
        conn.execute(
            "INSERT INTO chat_messages (conversation_id, role, content, citations) VALUES (?, 'assistant', ?, ?)",
            (conversation_id, result["answer"], citations_json),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (conversation_id,),
        )
        conn.commit()
        conn.close()

        result["conversation_id"] = conversation_id
        return JSONResponse(content=result)
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "answer": (
                    "The chatbot could not complete this request. Please check "
                    "whether the model server and chatbot indexes are running."
                ),
                "citations": [],
                "sources_used": 0,
                "tokens_used": 0,
                "conversation_id": conversation_id,
                "error": str(exc),
            },
        )


def _run_chat_query(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    trace=None,
) -> dict:
    """Run intent-aware retrieval and generation for the chatbot."""
    from src.chatbot.intent import classify_intent, get_casual_response
    from src.chatbot.retriever import hybrid_search
    from src.chatbot.answerer import generate_answer

    intent = classify_intent(question, trace=trace)
    if intent == "casual":
        return {
            "answer": get_casual_response(question),
            "citations": [],
            "sources_used": 0,
            "tokens_used": 0,
            "intent": "casual",
        }

    try:
        top_k = int(os.environ.get("CHATBOT_TOP_K", "8"))
        chunks = hybrid_search(question, db_file=DB_FILE, top_k=top_k, trace=trace)
    except (ImportError, ModuleNotFoundError):
        from src.chatbot.retriever import _fts5_search
        chunks = _fts5_search(question, DB_FILE, limit=15, trace=trace)
    except Exception:
        traceback.print_exc()
        from src.chatbot.retriever import _fts5_search
        chunks = _fts5_search(question, DB_FILE, limit=15, trace=trace)

    if not chunks:
        return {
            "answer": (
                "I could not find relevant information in the approved "
                "annotations to answer your question."
            ),
            "citations": [],
            "sources_used": 0,
            "tokens_used": 0,
            "intent": intent,
        }

    config: dict = {}
    config_path = "src/rule_extracter/annotator/annotation_config.yaml"
    if os.path.isfile(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        except Exception:
            pass

    result = generate_answer(
        question=question,
        chunks=chunks,
        config=config,
        chat_history=chat_history,
        trace=trace,
    )
    result["intent"] = intent
    return result


@app.post("/api/chat/reindex")
async def chat_reindex(request: Request):
    """Admin-only: rebuild chatbot indexes from rag_export_ready."""
    user = request.session.get("user")
    role = request.session.get("role")
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Admin only."})

    try:
        from src.chatbot.indexer import build_indexes
        from src.chatbot.tracing import new_trace

        trace = new_trace(username=user)
        stats = build_indexes(DB_FILE, force=True, trace=trace)
        conn = get_db_connection()
        add_audit_log(
            conn,
            user,
            "chat_reindex",
            "chatbot",
            f"Rebuilt chatbot indexes from rag_export_ready: {stats}",
            can_undo=0,
        )
        conn.commit()
        conn.close()
        return JSONResponse(content={"status": "success", "stats": stats})
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(exc)})


# ==========================================
# Routes: Conversation Persistence
# ==========================================
@app.post("/api/chat/conversations")
async def create_conversation(request: Request):
    """Create a new conversation for the current user."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conversation_id = str(uuid.uuid4())
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO conversations (id, username, title) VALUES (?, ?, NULL)",
        (conversation_id, user),
    )
    conn.commit()
    conn.close()

    return JSONResponse(content={
        "conversation_id": conversation_id,
        "title": None,
        "created_at": datetime.now().isoformat(),
    })


@app.get("/api/chat/conversations")
async def list_conversations(request: Request):
    """List all conversations for the current user, newest first."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    rows = conn.execute(
        """SELECT c.id, c.title, c.created_at, c.updated_at,
                  (SELECT COUNT(*) FROM chat_messages WHERE conversation_id = c.id) AS message_count
           FROM conversations c
           WHERE c.username = ?
           ORDER BY c.updated_at DESC""",
        (user,),
    ).fetchall()
    conn.close()

    return JSONResponse(content={
        "conversations": [
            {
                "id": r["id"],
                "title": r["title"] or "New conversation",
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": r["message_count"],
            }
            for r in rows
        ]
    })


@app.get("/api/chat/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request):
    """Load all messages for a specific conversation."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    conv = conn.execute(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND username = ?",
        (conversation_id, user),
    ).fetchone()
    if not conv:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Conversation not found."})

    messages = conn.execute(
        """SELECT role, content, citations, created_at
           FROM chat_messages
           WHERE conversation_id = ?
           ORDER BY id ASC""",
        (conversation_id,),
    ).fetchall()
    conn.close()

    return JSONResponse(content={
        "id": conv["id"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": [
            {
                "role": m["role"],
                "content": m["content"],
                "citations": json.loads(m["citations"]) if m["citations"] else [],
                "created_at": m["created_at"],
            }
            for m in messages
        ],
    })


@app.delete("/api/chat/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, request: Request):
    """Delete a conversation and all its messages."""
    user = request.session.get("user")
    if not user:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    conn = get_db_connection()
    conv = conn.execute(
        "SELECT id FROM conversations WHERE id = ? AND username = ?",
        (conversation_id, user),
    ).fetchone()
    if not conv:
        conn.close()
        return JSONResponse(status_code=404, content={"error": "Conversation not found."})

    conn.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (conversation_id,))
    conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    conn.commit()
    conn.close()

    return JSONResponse(content={"status": "success"})

@app.post("/api/logs/{log_id}/undo")
async def undo_system_action(log_id: int, request: Request):
    """
    Intelligent Undo Engine: Reverts the state based on the log type.
    """
    user = request.session.get("user")
    role = request.session.get("role")
    
    if not user or role != "Admin":
        return JSONResponse(status_code=403, content={"error": "Forbidden."})
        
    conn = get_db_connection()
    try:
        # Fetch the exact log entry
        log_entry = conn.execute("SELECT * FROM audit_logs WHERE id = ?", (log_id,)).fetchone()
        if not log_entry or not log_entry['can_undo']:
            return JSONResponse(status_code=400, content={"error": "Action cannot be undone."})
            
        action = log_entry['action']
        target = log_entry['target_id']
        
        # Intelligent Undo Engine mapping
        if action == "soft_delete":
            conn.execute("UPDATE documents SET is_deleted = 0 WHERE id = ?", (target,))
            # soft_delete flagged both tables — restoring must too, or they drift
            conn.execute("UPDATE pdf_documents SET is_deleted = 0 WHERE document_id = ?", (target,))
            details = f"Restored document {target}"

        elif action == "manual_add":
            # Cascade: reviews/resolutions referencing the removed rule would
            # otherwise remain as orphans (SQLite FKs are not enforced here)
            conn.execute("DELETE FROM doctor_reviews WHERE annotation_id = ?", (target,))
            conn.execute("DELETE FROM conflict_resolutions WHERE annotation_id = ?", (target,))
            conn.execute("DELETE FROM ai_annotations WHERE id = ?", (target,))
            details = f"Removed manually created rule {target}"

        elif action in ["accept", "refine", "reject"]:
            # Delete the specific doctor's review
            conn.execute("DELETE FROM doctor_reviews WHERE annotation_id = ? AND doctor_name = ? AND action = ?",
                         (target, log_entry['username'], action))
            recompute_rag_state(conn, target)
            details = f"Reverted doctor's '{action}' validation on rule {target}"

        else:
            return JSONResponse(status_code=400, content={"error": "Unknown undo type."})
        
        # Mark this log as undone so it can't be undone twice
        conn.execute("UPDATE audit_logs SET can_undo = 0 WHERE id = ?", (log_id,))
        
        # Log the undo action itself
        add_audit_log(conn, user, "undo", target, details, can_undo=0)
        conn.commit()
        
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=500, content={"error": str(e)})
        
    conn.close()
    return JSONResponse(content={"status": "success", "message": "Undo successful."})

# Backfill/refresh persisted RAG state on every startup. Guarantees the
# rag_status/final_data columns are consistent with doctor_reviews and
# conflict_resolutions even after external writes (database_seeder, a manual
# orchestrator run, or hand-edited SQL) that don't call recompute_rag_state.
_backfilled = recompute_all_rag_states()
print(f"RAG state backfill: {_backfilled} annotation(s) refreshed.")


def _startup_chatbot_index():
    """Build chatbot search indexes in a background thread on startup."""
    import threading

    def _index():
        try:
            from src.chatbot.indexer import build_indexes
            from src.chatbot.tracing import new_trace

            trace = new_trace(username="system")
            stats = build_indexes(DB_FILE, force=False, trace=trace)
            if any(v > 0 for v in stats.values()):
                print(f"[chatbot] Indexed from rag_export_ready: {stats}")
        except ImportError as exc:
            print(f"[chatbot] Dependencies missing, indexing skipped: {exc}")
        except Exception as exc:
            print(f"[chatbot] Indexing failed: {exc}")
            traceback.print_exc()

    thread = threading.Thread(target=_index, daemon=True)
    thread.start()


_startup_chatbot_index()

if __name__ == "__main__":
    print("🚀 Starting UKE AI Checklist Backend...")
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)
