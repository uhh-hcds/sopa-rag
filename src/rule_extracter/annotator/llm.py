import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Type, get_args, get_origin

import requests
from requests.adapters import HTTPAdapter
from pydantic import BaseModel, ValidationError

from .prompts import schema_instruction
from .schemas import ModelT, model_validate, pydantic_json_schema


class TruncatedLLMResponseError(ValueError):
    """The transport returned a token-limited response that is not complete."""

    def __init__(self, raw_text: str, finish_reason: str = "length") -> None:
        super().__init__(f"LLM response ended with finish_reason={finish_reason!r}")
        self.raw_text = raw_text
        self.finish_reason = finish_reason


class IncompleteBatchError(TruncatedLLMResponseError):
    """A batch was incomplete; recoverable items are diagnostic, not success."""

    def __init__(
        self,
        raw_text: str,
        finish_reason: str,
        partial_result: Optional[BaseModel] = None,
    ) -> None:
        super().__init__(raw_text, finish_reason)
        self.partial_result = partial_result


# =========================================================================
# HTTP CONNECTION POOL SINGLETON SETUP
# =========================================================================
_HTTP_SESSION: Optional[requests.Session] = None

def get_http_session() -> requests.Session:
    """
    Returns a thread-safe singleton HTTP session with connection pooling enabled.
    Reuses existing sockets to eliminate DNS/TCP/handshake overhead for every chunk.
    """
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        _HTTP_SESSION = requests.Session()
        # pool_connections: number of distinct host connection pools to keep track of
        # pool_maxsize: maximum number of concurrent active sockets to keep in the pool
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=100)
        _HTTP_SESSION.mount("http://", adapter)
        _HTTP_SESSION.mount("https://", adapter)
    return _HTTP_SESSION


# =========================================================================
# PARSING AND FORMATTING UTILITIES (UNCHANGED)
# =========================================================================
def strip_json_wrappers(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def iter_json_values(text: str) -> Iterable[Any]:
    decoder = json.JSONDecoder()
    stripped = strip_json_wrappers(text)

    for match in re.finditer(r"[\[{]", stripped):
        try:
            value, _ = decoder.raw_decode(stripped[match.start() :])
        except json.JSONDecodeError:
            continue
        yield value


def batch_model_info(model: Type[BaseModel]) -> Optional[tuple[str, str, Type[BaseModel]]]:
    fields = getattr(model, "model_fields", None) or getattr(model, "__fields__", {})
    candidates: List[tuple[str, str, Type[BaseModel]]] = []
    for field_name, field_info in fields.items():
        alias = getattr(field_info, "alias", None) or field_name
        annotation = getattr(field_info, "annotation", None) or getattr(
            field_info, "outer_type_", None
        )
        if get_origin(annotation) is not list:
            continue
        args = get_args(annotation)
        if not args or not isinstance(args[0], type) or not issubclass(args[0], BaseModel):
            continue
        candidates.append((field_name, alias, args[0]))

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Internal semantic-coverage metadata may sit beside the actual item list.
    # Select the well-known batch payload explicitly instead of weakening the
    # top-level wrapper check.
    for preferred in ("annotations", "candidates", "evidence_units"):
        for candidate in candidates:
            if candidate[0] == preferred or candidate[1] == preferred:
                return candidate
    return None


def recover_partial_batch(raw_text: str, model: Type[ModelT]) -> Optional[ModelT]:
    """Recover complete inner items without ever declaring the batch complete."""
    info = batch_model_info(model)
    if info is None:
        return None
    _, alias, item_model = info
    item_fields = getattr(item_model, "model_fields", None) or getattr(item_model, "__fields__", {})
    item_aliases = {
        getattr(field_info, "alias", None) or field_name
        for field_name, field_info in item_fields.items()
    }
    minimum_matches = 1 if len(item_aliases) <= 2 else 2
    recovered: List[BaseModel] = []
    seen: set[str] = set()

    for value in iter_json_values(raw_text):
        candidates: List[Any] = []
        if isinstance(value, dict) and isinstance(value.get(alias), list):
            candidates.extend(value[alias])
        elif isinstance(value, dict) and len(item_aliases.intersection(value.keys())) >= minimum_matches:
            candidates.append(value)

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            try:
                parsed = model_validate(item_model, normalize_legacy_enum_values(candidate))
            except ValidationError:
                continue
            fingerprint = json.dumps(
                parsed.model_dump(mode="json", by_alias=True)
                if hasattr(parsed, "model_dump")
                else parsed.dict(by_alias=True),  # type: ignore[attr-defined]
                sort_keys=True,
                ensure_ascii=False,
            )
            if fingerprint not in seen:
                seen.add(fingerprint)
                recovered.append(parsed)

    if not recovered:
        return None
    return model_validate(model, {alias: recovered})


def coerce_single_list_field(model: Type[ModelT], data: Any) -> Any:
    fields = getattr(model, "model_fields", None) or getattr(model, "__fields__", {})
    if len(fields) != 1:
        return data

    field_name = next(iter(fields))
    field_info = fields[field_name]
    alias = getattr(field_info, "alias", None) or field_name

    annotation = getattr(field_info, "annotation", None) or getattr(field_info, "outer_type_", None)
    args = get_args(annotation)
    if isinstance(data, dict) and alias not in data and field_name not in data and args:
        item_model = args[0]
        item_fields = getattr(item_model, "model_fields", None) or getattr(item_model, "__fields__", {})
        item_aliases = {
            getattr(info, "alias", None) or name
            for name, info in item_fields.items()
        }
        # Some otherwise useful model responses omit the one-field batch wrapper.
        # Wrap only when the object clearly looks like one list item.
        if item_aliases.intersection(data.keys()):
            return {alias: [data]}

    if not isinstance(data, list):
        return data

    if args and data and not isinstance(data[0], dict):
        item_model = args[0]
        item_fields = getattr(item_model, "model_fields", None) or getattr(item_model, "__fields__", {})
        if len(item_fields) == 1:
            item_field_name = next(iter(item_fields))
            item_field_info = item_fields[item_field_name]
            item_alias = getattr(item_field_info, "alias", None) or item_field_name
            return {alias: [{item_alias: item} for item in data]}

    return {alias: data}


def normalize_list_fields(model: Type[ModelT], data: Any) -> Any:
    if not isinstance(data, dict):
        return data

    normalized = dict(data)
    fields = getattr(model, "model_fields", None) or getattr(model, "__fields__", {})
    for field_name, field_info in fields.items():
        annotation = getattr(field_info, "annotation", None) or getattr(field_info, "outer_type_", None)
        if get_origin(annotation) is not list:
            continue

        alias = getattr(field_info, "alias", None) or field_name
        key = alias if alias in normalized else field_name if field_name in normalized else None
        if key is None:
            continue

        value = normalized[key]
        if value is None:
            normalized[key] = []
        elif isinstance(value, str):
            normalized[key] = [value] if value.strip() else []

    return normalized


def normalize_legacy_enum_values(data: Any) -> Any:
    """Map superseded certainty labels without changing the persisted schema."""
    if isinstance(data, list):
        return [normalize_legacy_enum_values(item) for item in data]
    if not isinstance(data, dict):
        return data

    normalized: Dict[str, Any] = {}
    for key, value in data.items():
        if key == "certainty" and isinstance(value, str):
            value = {
                "probable": "conditional",
                "unclear": "speculative",
            }.get(value.strip().lower(), value)
        normalized[key] = normalize_legacy_enum_values(value)
    return normalized

def parse_llm_json(
    raw_text: str,
    model: Type[ModelT],
    allow_extraction: bool,
    require_top_level_wrapper: bool = False,
) -> ModelT:
    errors: List[str] = []
    candidate_data: List[Any] = []
    stripped = strip_json_wrappers(raw_text)

    try:
        candidate_data.append(json.loads(stripped))
    except json.JSONDecodeError as e:
        errors.append(f"json_decode_error: {e}")

    if allow_extraction and not require_top_level_wrapper:
        candidate_data.extend(iter_json_values(raw_text))

    seen = set()
    for data in candidate_data:
        try:
            fingerprint = json.dumps(data, sort_keys=True, ensure_ascii=False)
        except TypeError:
            fingerprint = repr(data)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)

        try:
            migrated = normalize_legacy_enum_values(data)
            if require_top_level_wrapper:
                info = batch_model_info(model)
                if info is None:
                    raise ValueError(f"{model.__name__} is not a one-list-field batch model")
                field_name, alias, _ = info
                if not isinstance(migrated, dict) or not isinstance(
                    migrated.get(alias, migrated.get(field_name)), list
                ):
                    raise ValueError(
                        f"Missing complete top-level batch wrapper {alias!r}"
                    )
                coerced = migrated
            else:
                coerced = coerce_single_list_field(model, migrated)
            normalized = normalize_list_fields(model, coerced)
            return model_validate(model, normalized)
        except (ValidationError, ValueError) as e:
            errors.append(f"validation_error: {e}")

    # Fallback exception with raw text trace for fast debugging
    error_msg = "; ".join(errors) if errors else "unknown validation error"
    raise ValueError(
        f"Failed to parse LLM output into {model.__name__}. "
        f"Errors: {error_msg}. "
        f"Raw output preview: {raw_text[:300]}"
    )

def apply_structured_output_payload(
    payload: Dict[str, Any],
    response_model: Type[BaseModel],
    schema_name: str,
    mode: str,
) -> None:
    schema = pydantic_json_schema(response_model)
    if mode == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": schema, "strict": True},
        }
    elif mode == "guided_json":
        payload["guided_json"] = schema
    elif mode == "prompt_only":
        schema_text = schema_instruction(response_model)
        if payload["messages"] and payload["messages"][0].get("role") == "system":
            payload["messages"][0]["content"] = f"{payload['messages'][0].get('content', '')}\n\n{schema_text}"
        else:
            payload["messages"].insert(0, {"role": "system", "content": schema_text})
    else:
        raise ValueError(f"Unknown structured_output_mode: {mode}")


# =========================================================================
# POOLED UPSTREAM SERVICE ROUTINES
# =========================================================================
def call_llm_structured(
    api_url: str,
    model_name: str,
    messages: List[Dict[str, str]],
    response_model: Type[ModelT],
    schema_name: str,
    mode: str,
    temperature: float,
    max_tokens: int,
    timeout_seconds: int,
    allow_json_extraction: bool,
    enable_thinking: Optional[bool] = None,
    require_complete_batch: Optional[bool] = None,
) -> ModelT:
    prepared_messages = [dict(message) for message in messages]

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": prepared_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    apply_structured_output_payload(payload, response_model, schema_name, mode)

    # Modified: Reuses an open connection from the session socket pool
    session = get_http_session()
    response = session.post(api_url, json=payload, timeout=timeout_seconds)

    if response.status_code >= 400:
        logging.error("Structured LLM request failed: HTTP %s %s", response.status_code, response.text[:1000])
    if response.status_code >= 400 and mode in {"json_schema", "guided_json"}:
        raise RuntimeError(
            f"Structured LLM request failed with HTTP {response.status_code}. "
            "Try structured_output_mode: prompt_only or the other structured mode. "
            f"Response preview: {response.text[:500]}"
        )
    response.raise_for_status()

    try:
        data = response.json()
    except Exception as json_err:
        raise RuntimeError(
            f"Critical Infrastructure Error: Upstream response payload was not valid JSON. "
            f"Likely an intermediary proxy, firewall, or gateway error page. Internal trace: {json_err}"
        )

    choice = data["choices"][0]
    message = choice.get("message", {})
    raw = message.get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    strict_batch = (
        batch_model_info(response_model) is not None
        if require_complete_batch is None
        else bool(require_complete_batch)
    )
    logging.debug(
        "LLM response schema=%s finish_reason=%s content_preview=%r",
        schema_name,
        choice.get("finish_reason"),
        raw[:1200],
    )
    if strict_batch and finish_reason.casefold() in {"length", "max_tokens"}:
        partial = recover_partial_batch(raw, response_model)
        logging.error(
            "Incomplete structured batch schema=%s finish_reason=%s raw_response=%r",
            schema_name,
            finish_reason,
            raw,
        )
        raise IncompleteBatchError(raw, finish_reason, partial)
    try:
        return parse_llm_json(
            raw,
            response_model,
            allow_json_extraction,
            require_top_level_wrapper=strict_batch,
        )
    except Exception:
        partial = recover_partial_batch(raw, response_model) if strict_batch else None
        logging.error(
            "Failed to parse LLM response schema=%s message_keys=%s raw_preview=%r",
            schema_name,
            sorted(message.keys()),
            raw[:1200],
        )
        if strict_batch:
            logging.error(
                "Rejected incomplete/malformed structured batch schema=%s raw_response=%r",
                schema_name,
                raw,
            )
        if strict_batch and partial is not None:
            raise IncompleteBatchError(raw, "incomplete_or_malformed", partial)
        raise


def call_llm_vision_structured(
    api_url: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    response_model: Type[ModelT],
    schema_name: str,
    mode: str,
    temperature: float,
    max_tokens: int,
    timeout_seconds: int,
    allow_json_extraction: bool,
    enable_thinking: Optional[bool] = None,
    require_complete_batch: Optional[bool] = None,
) -> ModelT:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    apply_structured_output_payload(payload, response_model, schema_name, mode)

    # Modified: Reuses an open connection from the session socket pool
    session = get_http_session()
    response = session.post(api_url, json=payload, timeout=timeout_seconds)

    if response.status_code >= 400:
        logging.error("Structured vision request failed: HTTP %s %s", response.status_code, response.text[:1000])
    if response.status_code >= 400 and mode in {"json_schema", "guided_json"}:
        raise RuntimeError(
            f"Structured vision request failed with HTTP {response.status_code}. "
            "Try structured_output_mode: prompt_only or the other structured mode. "
            f"Response preview: {response.text[:500]}"
        )
    response.raise_for_status()

    try:
        data = response.json()
    except Exception as json_err:
        raise RuntimeError(
            f"Critical Infrastructure Error: Upstream vision response payload was not valid JSON. "
            f"Likely an intermediary proxy, firewall, or gateway error page. Internal trace: {json_err}"
        )

    choice = data["choices"][0]
    message = choice.get("message", {})
    raw = message.get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    strict_batch = (
        batch_model_info(response_model) is not None
        if require_complete_batch is None
        else bool(require_complete_batch)
    )
    logging.debug(
        "Vision response schema=%s finish_reason=%s content_preview=%r",
        schema_name,
        choice.get("finish_reason"),
        raw[:1200],
    )
    if strict_batch and finish_reason.casefold() in {"length", "max_tokens"}:
        partial = recover_partial_batch(raw, response_model)
        logging.error(
            "Incomplete structured vision batch schema=%s finish_reason=%s raw_response=%r",
            schema_name,
            finish_reason,
            raw,
        )
        raise IncompleteBatchError(raw, finish_reason, partial)
    try:
        return parse_llm_json(
            raw,
            response_model,
            allow_json_extraction,
            require_top_level_wrapper=strict_batch,
        )
    except Exception:
        partial = recover_partial_batch(raw, response_model) if strict_batch else None
        logging.error(
            "Failed to parse vision response schema=%s message_keys=%s raw_preview=%r",
            schema_name,
            sorted(message.keys()),
            raw[:1200],
        )
        if strict_batch:
            logging.error(
                "Rejected incomplete/malformed vision batch schema=%s raw_response=%r",
                schema_name,
                raw,
            )
        if strict_batch and partial is not None:
            raise IncompleteBatchError(raw, "incomplete_or_malformed", partial)
        raise


def call_llm_vision_raw(
    api_url: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout_seconds: int,
    enable_thinking: Optional[bool] = None,
    reject_truncation: bool = False,
) -> str:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    # Modified: Reuses an open connection from the session socket pool
    session = get_http_session()
    response = session.post(api_url, json=payload, timeout=timeout_seconds)

    if response.status_code >= 400:
        logging.error("Vision request failed: HTTP %s %s", response.status_code, response.text[:1000])
    response.raise_for_status()

    try:
        data = response.json()
    except Exception as json_err:
        raise RuntimeError(
            f"Critical Infrastructure Error: Upstream raw vision response payload was not valid JSON. "
            f"Likely an intermediary proxy, firewall, or gateway error page. Internal trace: {json_err}"
        )

    choice = data["choices"][0]
    raw = choice.get("message", {}).get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    logging.debug("Vision raw response finish_reason=%s preview=%r", finish_reason, raw[:1200])
    if reject_truncation and finish_reason.casefold() in {"length", "max_tokens"}:
        logging.error(
            "Incomplete raw vision response finish_reason=%s raw_response=%r",
            finish_reason,
            raw,
        )
        raise TruncatedLLMResponseError(raw, finish_reason)
    return raw
