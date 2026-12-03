"""Generate traceable answers using the VLM via existing OpenAI-compatible API."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from .tracing import (
    TraceContext,
    trace_generation,
    trace_citations,
    trace_error,
)

logger = logging.getLogger(__name__)

# Default VLM endpoint (same as the rest of the system)
DEFAULT_API_URL = "http://127.0.0.1:8000/v1/chat/completions"
DEFAULT_MODEL = "qwen2.5-vl-7b-instruct"

_CITATION_RE = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")


def generate_answer(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    trace: TraceContext | None = None,
) -> dict[str, Any]:
    """Call the VLM to synthesize an answer from retrieved chunks.

    Returns ``answer`` (str), ``citations`` (list of per-source evidence),
    ``sources_used`` (int), and ``tokens_used`` (int).
    """
    cfg = config or {}
    chat_cfg = cfg.get("chatbot_llm", {}) or {}
    llm_cfg = cfg.get("llm", {}) or {}
    api_url = (
        os.environ.get("CHATBOT_API_URL")
        or chat_cfg.get("api_url")
        or llm_cfg.get("api_url")
        or DEFAULT_API_URL
    )
    model = (
        os.environ.get("CHATBOT_MODEL")
        or chat_cfg.get("model")
        or llm_cfg.get("model")
        or DEFAULT_MODEL
    )
    temperature = float(os.environ.get("CHATBOT_TEMPERATURE") or chat_cfg.get("temperature", llm_cfg.get("temperature", 0.0)))
    # Chat answers should be much shorter than extraction generations. Keeping
    # this separate avoids sending a 4K extraction budget to small chat models.
    max_tokens = int(os.environ.get("CHATBOT_MAX_TOKENS") or chat_cfg.get("max_tokens", 768))
    timeout = int(os.environ.get("CHATBOT_TIMEOUT_SECONDS") or chat_cfg.get("timeout_seconds", llm_cfg.get("timeout_seconds", 180)))
    input_char_budget = int(os.environ.get("CHATBOT_INPUT_CHAR_BUDGET") or chat_cfg.get("input_char_budget", 7000))

    # Build context with numbered citations
    context_blocks, citation_map = _build_context(chunks)

    messages = _build_messages(question, context_blocks, chat_history)

    input_chars = sum(len(m.get("content", "")) for m in messages)
    llm_t0 = time.time()
    finish_reason = "unknown"
    try:
        raw_answer = _call_llm(
            api_url=api_url,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            input_char_budget=input_char_budget,
        )
        # Approximate finish_reason from LLM response (logged in _call_llm debug)
        finish_reason = "stop" if raw_answer else "empty"
    except Exception as exc:
        if trace:
            trace_error(trace, "generation.llm_call", type(exc).__name__, str(exc))
        raise

    llm_ms = (time.time() - llm_t0) * 1000
    output_chars = len(raw_answer)

    if trace:
        trace_generation(trace, model, input_chars, output_chars, llm_ms, finish_reason)

    # Parse citations out of the answer. Some chat models answer correctly but
    # omit or under-use bracketed references, so augment model citations with a
    # small set of retrieved supporting sources for UI traceability.
    answer_text, used_refs = _parse_citations(raw_answer)
    valid_refs = [r for r in used_refs if r in citation_map]
    orphan_refs = [r for r in used_refs if r not in citation_map]
    citations = _build_answer_citations(citation_map, valid_refs)

    if trace:
        trace_citations(
            trace,
            total_refs_detected=len(used_refs),
            valid_refs=len(valid_refs),
            orphan_refs=len(orphan_refs),
        )

    return {
        "answer": answer_text,
        "citations": citations,
        "sources_used": len(citations),
        "tokens_used": len(raw_answer.split()),  # rough estimate
    }


def _build_answer_citations(
    citation_map: dict[int, dict[str, Any]],
    valid_refs: list[int],
) -> list[dict[str, Any]]:
    """Return model citations plus retrieved-source fallbacks.

    The chatbot UI needs stable document/page/annotation references even when
    the model forgets to format inline citations. Model-selected references are
    preserved first, then the top retrieved sources are added as supporting
    references up to ``CHATBOT_FALLBACK_CITATION_LIMIT``.
    """
    fallback_enabled = os.environ.get("CHATBOT_ENABLE_FALLBACK_CITATIONS", "1").lower()
    if fallback_enabled in {"0", "false", "no", "off"}:
        return [
            {**citation_map[ref], "citation_origin": "model"}
            for ref in valid_refs
            if ref in citation_map
        ]

    try:
        fallback_limit = int(os.environ.get("CHATBOT_FALLBACK_CITATION_LIMIT", "5"))
    except ValueError:
        fallback_limit = 5
    fallback_limit = max(fallback_limit, 0)

    citations: list[dict[str, Any]] = []
    seen_refs: set[int] = set()

    for ref in valid_refs:
        if ref in citation_map and ref not in seen_refs:
            citations.append({**citation_map[ref], "citation_origin": "model"})
            seen_refs.add(ref)

    for ref in sorted(citation_map):
        if len(citations) >= fallback_limit:
            break
        if ref in seen_refs:
            continue
        citations.append({**citation_map[ref], "citation_origin": "retrieval_fallback"})
        seen_refs.add(ref)

    return citations


def _build_context(
    chunks: list[dict[str, Any]],
) -> tuple[str, dict[int, dict[str, Any]]]:
    """Format chunks into a numbered context string and a citation lookup map."""
    blocks: list[str] = []
    citation_map: dict[int, dict[str, Any]] = {}

    # Deduplicate by removing chunks with very similar text
    seen_texts: set[str] = set()

    ref = 0
    for chunk in chunks:
        text = (chunk.get("chunk_text") or "").strip()
        norm = re.sub(r"\s+", " ", text.lower())
        if norm in seen_texts or len(text) < 20:
            continue
        seen_texts.add(norm)

        ref += 1
        doc_id = chunk.get("document_id", "Unknown")
        filename = chunk.get("filename") or doc_id
        page = chunk.get("page") or "?"
        section = chunk.get("section") or "Unknown section"
        chunk_type = chunk.get("chunk_type", "")
        annotation_id = chunk.get("annotation_id")
        acceptance_level = chunk.get("acceptance_level") or "default"
        confirmed_count = chunk.get("confirmed_count") or 0
        recommendation_type = chunk.get("recommendation_type") or "unknown"

        label = f"[{ref}]"
        if chunk_type in {"annotation", "rag_annotation"}:
            label += " (VALIDATED RULE)"
        blocks.append(
            f"{label} Document: {filename} | Page: {page} | "
            f"Annotation: {annotation_id} | Type: {recommendation_type} | "
            f"Trust: {acceptance_level}, confirmations: {confirmed_count} | "
            f"Section: {section}\n"
            f'"""{text}"""'
        )

        citation_map[ref] = {
            "ref": ref,
            "document_id": doc_id,
            "document_name": filename,
            "page": page,
            "section": section,
            "chunk_type": chunk_type,
            "excerpt": chunk.get("source_excerpt") or text[:300],
            "annotation_id": annotation_id,
            "acceptance_level": acceptance_level,
            "confirmed_count": confirmed_count,
            "final_source": chunk.get("final_source"),
            "rag_updated_at": chunk.get("rag_updated_at"),
            "recommendation_type": recommendation_type,
        }

    return "\n\n---\n\n".join(blocks), citation_map


def _build_messages(
    question: str,
    context: str,
    chat_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    instructions = (
        "You are a precise clinical assistant that answers questions based ONLY "
        "on the provided validated annotation context. You MUST cite every claim "
        "using reference numbers in brackets, e.g. [1], [2,4].\n\n"
        "RULES:\n"
        "1. Never fabricate information. If the context doesn't contain the "
        "answer, say so clearly.\n"
        "2. Each clinical claim must be backed by at least one citation.\n"
        "3. Be concise but complete. Include drug names, doses, routes, and "
        "conditions exactly as stated in the source.\n"
        "4. Answer in German when the question is German; otherwise answer in "
        "the same language as the question.\n"
        "5. Do not reference citation numbers that don't exist in the context.\n"
        "6. If multiple sources agree or disagree, note this explicitly.\n"
        "7. Prefix your response with a short one-line summary, then provide "
        "details with citations.\n"
        "8. Do not use external medical knowledge, even if you know it. The "
        "only allowed source is the provided annotation context."
    )

    user = f"SYSTEM INSTRUCTIONS:\n\n{instructions}\n\nCONTEXT:\n\n{context}\n\nQUESTION: {question}"

    # MedGemma/Gemma chat templates require roles to alternate strictly as
    # user/assistant/user/assistant and do not accept a separate system role.
    messages: list[dict[str, str]] = []

    # Include recent chat history for multi-turn context (last 6 messages).
    # The frontend already appends the current user question locally before
    # sending, so drop an identical trailing user message to avoid user/user.
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            if role == "user" and content == question.strip():
                continue
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n\n" + content
            else:
                messages.append({"role": role, "content": content})

    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if messages and messages[-1]["role"] == "user":
        messages.pop()

    messages.append({"role": "user", "content": user})
    return messages


def _call_llm(
    api_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: int,
    input_char_budget: int,
) -> str:
    """Call the VLM via the existing OpenAI-compatible API, reusing connection pool."""
    import requests
    # Reuse singleton HTTP session (same pattern as src/rule_extracter/annotator/llm.py)
    session = _get_chat_http_session()

    # Trim context to fit within token budget (conservative char-based estimate)
    messages = _trim_messages(messages, max_input_chars=input_char_budget)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    t0 = time.time()
    try:
        attempts = int(os.environ.get("CHATBOT_LLM_RETRIES", "3"))
    except ValueError:
        attempts = 3
    attempts = max(attempts, 1)

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = session.post(api_url, json=payload, timeout=timeout)
            try:
                resp.raise_for_status()
            except requests.HTTPError as exc:
                detail = resp.text[:1000].strip()
                # 400-level request errors are usually deterministic prompt/API
                # errors, except 429 rate limits which may recover.
                if resp.status_code < 500 and resp.status_code != 429:
                    raise RuntimeError(
                        f"{resp.status_code} {resp.reason} from model endpoint. "
                        f"Response body: {detail}"
                    ) from exc
                raise

            data = resp.json()
            choice = data["choices"][0]
            content = choice.get("message", {}).get("content", "")
            logger.debug(
                "Chat LLM: finish=%s time=%.1fs preview=%r",
                choice.get("finish_reason"),
                time.time() - t0,
                content[:200],
            )
            return content or ""
        except Exception as exc:
            last_error = exc
            if attempt >= attempts:
                break
            wait_seconds = min(2.0 * attempt, 5.0)
            logger.warning(
                "Chat LLM call failed on attempt %d/%d, retrying in %.1fs: %s",
                attempt,
                attempts,
                wait_seconds,
                exc,
            )
            time.sleep(wait_seconds)

    logger.error("Chat LLM call failed: %s", last_error)
    raise RuntimeError(f"Failed to generate answer: {last_error}") from last_error


# ── singleton HTTP session (connection pooling) ────────────────────────────
_CHAT_SESSION = None


def _get_chat_http_session() -> 'requests.Session':
    global _CHAT_SESSION
    if _CHAT_SESSION is None:
        import requests
        from requests.adapters import HTTPAdapter

        _CHAT_SESSION = requests.Session()
        adapter = HTTPAdapter(pool_connections=2, pool_maxsize=10)
        _CHAT_SESSION.mount("http://", adapter)
        _CHAT_SESSION.mount("https://", adapter)
    return _CHAT_SESSION


def _trim_messages(
    messages: list[dict[str, str]],
    max_input_chars: int = 12000,
) -> list[dict[str, str]]:
    """Trim the last user message (which contains the context) to stay within budget.

    12,000 chars ≈ 6,000 tokens for German text — leaves ~10K tokens for the
    model's output and overhead in a 16K context window.
    """
    total = sum(len(m.get("content", "")) for m in messages)
    if total <= max_input_chars:
        return messages

    # Find the last user message (it carries the context) and truncate it
    trimmed = list(messages)
    budget_per_msg = max_input_chars // max(len(trimmed), 1)
    for i in range(len(trimmed) - 1, -1, -1):
        content = trimmed[i].get("content", "")
        if len(content) > budget_per_msg:
            # Keep the system prompt intact; trim only user/assistant messages
            if trimmed[i].get("role") == "system":
                continue
            # Truncate from the middle to preserve beginning and end
            half = budget_per_msg // 2
            trimmed[i]["content"] = (
                content[:half] + "\n\n... [truncated for length] ...\n\n" + content[-half:]
            )
    return trimmed


def _parse_citations(raw: str) -> tuple[str, list[int]]:
    """Extract citation references from the answer and clean up formatting."""
    used_refs: list[int] = []

    def record_ref(match: re.Match) -> str:
        nums = [int(n.strip()) for n in match.group(1).split(",") if n.strip().isdigit()]
        for n in nums:
            if n not in used_refs:
                used_refs.append(n)
        return match.group(0)  # keep the original marker

    cleaned = _CITATION_RE.sub(record_ref, raw)
    return cleaned.strip(), used_refs
