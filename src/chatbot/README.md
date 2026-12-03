# Clinical Annotation Chatbot

This package contains the runtime RAG chatbot used by the application UI.

The chatbot is intentionally grounded in the validated annotation database. It does not read raw PDFs directly and it does not build context from every extracted annotation. Its source of truth is the SQLite view:

```sql
SELECT * FROM rag_export_ready;
```

That view is maintained by the main app and already filters out rejected rules, unresolved conflicts, unfinished edits, and deleted documents.

## Runtime Flow

```text
User question
-> src.chatbot.indexer builds/updates searchable chunks from rag_export_ready
-> src.chatbot.retriever retrieves the most relevant approved annotation chunks
-> src.chatbot.answerer sends only those chunks to the configured model
-> answer + citations are returned to the UI
```

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Small public API: `query()`, `reindex()`, and `is_available()`. |
| `indexer.py` | Creates `chatbot_chunks`, `chatbot_fts`, and optional vector embeddings from `rag_export_ready`. |
| `retriever.py` | Performs hybrid retrieval: FTS5 keyword search plus optional vector search, merged with Reciprocal Rank Fusion. |
| `answerer.py` | Builds the model prompt, calls the OpenAI-compatible model endpoint, parses citations, and attaches fallback citations when needed. |
| `intent.py` | Handles casual/non-clinical messages so the model is not called unnecessarily. |
| `tracing.py` | Emits structured JSON logs for indexing, retrieval, generation, and errors. |

## Model Configuration

The model endpoint is configured with environment variables. On the university setup we have been using MedGemma through the OpenAI-compatible vLLM endpoint:

```bash
CHATBOT_API_URL="http://ltgpu3:8001/v1/chat/completions"
CHATBOT_MODEL="medgemma-4b"
CHATBOT_TOP_K=10
CHATBOT_MAX_TOKENS=512
CHATBOT_INPUT_CHAR_BUDGET=4500
CHATBOT_FALLBACK_CITATION_LIMIT=5
CHATBOT_LLM_RETRIES=3
```

If these variables are not set, the code falls back to the defaults in `answerer.py`.

## Retrieval

The chatbot uses two retrieval modes:

- FTS5 keyword search, which works with the core dependencies.
- Optional vector search, enabled when `sentence-transformers` and `faiss` are available.

If vector dependencies are missing, the chatbot still works in keyword-only mode. This is expected on lighter environments.

## Citation Contract

Every answer should be traceable back to:

- document name,
- page,
- annotation ID,
- recommendation type,
- acceptance level,
- confirmation count.

The model is asked to cite inline references such as `[1]`. If it answers but forgets citation formatting, `answerer.py` adds the top retrieved annotation sources as `retrieval_fallback` citations so the UI can still show document/page/annotation references.

## Backend Endpoints

The main FastAPI app exposes:

| Endpoint | Purpose |
|---|---|
| `POST /api/chat/query` | Ask the chatbot a question. |
| `POST /api/chat/reindex` | Rebuild chatbot indexes from `rag_export_ready`. |
| `POST /api/chat/conversations` | Start a saved conversation. |
| `GET /api/chat/conversations` | List saved conversations. |
| `GET /api/chat/conversations/{conversation_id}` | Load a conversation. |
| `DELETE /api/chat/conversations/{conversation_id}` | Delete a conversation. |

## Local Checks

```bash
python -m compileall main.py src/chatbot
python -c "from src.chatbot.indexer import build_indexes; print(build_indexes('uke_database.db', force=True))"
```

To inspect the index manually:

```sql
SELECT COUNT(*) FROM rag_export_ready;
SELECT chunk_type, COUNT(*) FROM chatbot_chunks GROUP BY chunk_type;
```

## Important Notes

- The chatbot should stay annotation-only.
- Do not bypass `rag_export_ready` unless the database contract changes.
- Generated indexes live in SQLite and can be rebuilt; they are derived data.
- The UI should display citations rather than hiding them, because source traceability is one of the project requirements.
