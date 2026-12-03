import logging
import yaml
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG_PATH = Path("src/rule_extracter/annotator/annotation_config.yaml")

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def llm_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    llm_cfg = config.get("llm", {})
    return {
        "api_url": llm_cfg["api_url"],
        "model_name": llm_cfg["model"],
        "mode": llm_cfg.get("structured_output_mode", "guided_json"),
        "temperature": float(llm_cfg.get("temperature", 0.0)),
        "max_tokens": int(llm_cfg.get("max_tokens", 2048)),
        "timeout_seconds": int(llm_cfg.get("timeout_seconds", 180)),
        "allow_json_extraction": bool(llm_cfg.get("allow_json_extraction_fallback", True)),
        "enable_thinking": llm_cfg.get("enable_thinking"),
    }


def batch_retry_settings(
    config: Dict[str, Any],
    base_settings: Dict[str, Any],
    scope: str = "annotation",
) -> Dict[str, Any]:
    """Return a bounded token-only retry without weakening batch validation."""
    scoped_cfg = config.get(scope, {})
    retry = dict(base_settings)
    multiplier = float(scoped_cfg.get("batch_retry_token_multiplier", 2.0))
    retry_max = max(
        int(base_settings["max_tokens"]),
        int(
        scoped_cfg.get(
            "batch_retry_max_tokens",
            max(int(base_settings["max_tokens"]), 8192),
        )
        ),
    )
    retry["max_tokens"] = min(
        retry_max,
        max(
            int(base_settings["max_tokens"]) + 512,
            int(int(base_settings["max_tokens"]) * multiplier),
        ),
    )
    return retry

def setup_logging(log_path: str, level_str: str = "INFO") -> None:
    """
    Configures standard Python logging to stream into the exact file path
    provided by the caller. No hidden adjustments or forced extensions.
    """
    numeric_level = getattr(logging, level_str.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # PROPER CLEANUP: Close existing handlers to prevent OS file descriptor leaks
    for handler in root.handlers[:]:
        handler.close()
        root.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    root.addHandler(console_handler)

def vision_config_value(vision_cfg: Dict[str, Any], key: str, default: Any) -> Any:
    value = vision_cfg.get(key, default)
    return default if value is None else value

def vision_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    base = llm_settings(config)
    vision_cfg = config.get("vision", {})
    llm_cfg = config.get("llm", {})
    return {
        "api_url": vision_config_value(vision_cfg, "api_url", base["api_url"]),
        "model_name": vision_config_value(vision_cfg, "model", base["model_name"]),
        "mode": vision_config_value(vision_cfg, "structured_output_mode", base["mode"]),
        "temperature": float(vision_config_value(vision_cfg, "temperature", base["temperature"])),
        "max_tokens": int(vision_config_value(vision_cfg, "max_tokens", max(base["max_tokens"], 2048))),
        "timeout_seconds": int(vision_config_value(vision_cfg, "timeout_seconds", base["timeout_seconds"])),
        "allow_json_extraction": bool(
            vision_config_value(
                vision_cfg,
                "allow_json_extraction_fallback",
                llm_cfg.get("allow_json_extraction_fallback", True),
            )
        ),
        "enable_thinking": vision_cfg["enable_thinking"] if "enable_thinking" in vision_cfg else base.get("enable_thinking"),
    }
