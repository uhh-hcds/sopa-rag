"""Intent classifier for distinguishing casual/conversational queries from
document-related clinical questions.

Returns one of three categories:
- ``casual``: Greetings, thanks, small talk — answer conversationally, no retrieval.
- ``document``: Clinical / document-related question — retrieve + cite.
- ``ambiguous``: Contains casual language but may still require retrieval.
"""

from __future__ import annotations

import re
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from .tracing import TraceContext

Intent = Literal["casual", "document", "ambiguous"]

# ── Patterns for casual / conversational queries ──────────────────────────
# These are applied case-insensitively against the stripped question.

# Simple greetings — match the whole string (nothing after the greeting)
_GREETING_PATTERNS: list[str] = [
    r"^(hi|hello|hey|hola|howdy|morning|afternoon|evening|yo)\s*(there)?[.!]*\s*$",
    r"^(good\s+(morning|afternoon|evening|day))[.!]*\s*$",
    r"^(hallo|moin|servus)\s*(zusammen)?[.!]*\s*$",
    r"^(guten\s+(morgen|tag|abend))[.!]*\s*$",
    # Compound greetings: "hello, good morning", "hi there, good afternoon", etc.
    r"^(hi|hello|hey)\s*,?\s*(there)?\s*,?\s*(good\s+(morning|afternoon|evening|day))[.!]*\s*$",
    r"^(hallo|moin)\s*,?\s*(guten\s+(morgen|tag|abend))[.!]*\s*$",
]

# Gratitude / appreciation
_GRATITUDE_PATTERNS: list[str] = [
    r"^(thanks|thank\s*you|thx|ty|tyvm|cheers|danke|danke\s*schoen|vielen\s*dank|besten\s*dank)[.!]*\s*$",
    r"^(thanks|thank\s*you)\s+(for|so\s+much|very\s+much)[.!]*\s*$",
    r"^(i\s+)?appreciate\s+(it|that|your\s+help)[.!]*\s*$",
]

# Farewells
_FAREWELL_PATTERNS: list[str] = [
    r"^(bye|goodbye|see\s+you|ttyl|talk\s+later|cu|tschüs?s?|auf\s+wiedersehen|bis\s+spaeter|bis\s+dann)[.!]*\s*$",
]

# Small talk / chitchat
_SMALLTALK_PATTERNS: list[str] = [
    r"^(how\s+are\s+you|how('?s|is)\s+it\s+going|what('?s|is)\s+up|how\s+do\s+you\s+do)[?!.]*\s*$",
    r"^(wie\s+geht'?s|wie\s+geht\s+es\s+(dir|ihnen)?|alles\s+gut)[?!.]*\s*$",
    r"^(what\s+can\s+you\s+do|what\s+do\s+you\s+do|what\s+are\s+you|who\s+are\s+you)[?!.]*\s*$",
    r"^(was\s+kannst\s+du\s+(tun|machen)|was\s+koennen\s+sie\s+(tun|machen)|was\s+machst\s+du|wer\s+bist\s+du|was\s+bist\s+du)[?!.]*\s*$",
    r"^(tell\s+me\s+a\s+joke|make\s+me\s+laugh|be\s+funny)[.!]*\s*$",
    r"^(okay|ok|alright|cool|nice|got\s+it|understood|i\s+see|verstanden|alles\s+klar)[.!]*\s*$",
    r"^(yes|no|yep|nope|sure|absolutely|definitely|maybe|perhaps|possibly|ja|nein|klar|vielleicht)[.!]*\s*$",
    r"^(sorry|excuse\s+me|pardon|my\s+bad|my\s+fault|oops)[.!]*\s*$",
]

_compiled_greetings = [re.compile(p, re.IGNORECASE) for p in _GREETING_PATTERNS]
_compiled_gratitude = [re.compile(p, re.IGNORECASE) for p in _GRATITUDE_PATTERNS]
_compiled_farewells = [re.compile(p, re.IGNORECASE) for p in _FAREWELL_PATTERNS]
_compiled_smalltalk = [re.compile(p, re.IGNORECASE) for p in _SMALLTALK_PATTERNS]


def classify_intent(question: str, trace: TraceContext | None = None) -> Intent:
    """Classify a user question as ``casual``, ``document``, or ``ambiguous``.

    Args:
        question: The raw user question string.
        trace: Optional trace context for structured logging.

    Returns:
        One of ``"casual"``, ``"document"``, or ``"ambiguous"``.
    """
    stripped = question.strip()
    if not stripped:
        return "casual"

    q_lower = stripped.lower()

    # defer import to avoid circular dependency at module level
    from .tracing import trace_intent

    def _emit(result: Intent) -> Intent:
        if trace:
            trace_intent(trace, question, result)
        return result

    # ── Check casual patterns ─────────────────────────────────────────────
    if _matches_any(q_lower, _compiled_greetings):
        return _emit("casual")
    if _matches_any(q_lower, _compiled_gratitude):
        return _emit("casual")
    if _matches_any(q_lower, _compiled_farewells):
        return _emit("casual")
    if _matches_any(q_lower, _compiled_smalltalk):
        return _emit("casual")

    # ── Check for ambiguous: casual language mixed with clinical terms ─────
    if _is_ambiguous(stripped):
        return _emit("ambiguous")

    # ── Default: treat as a document-related question ──────────────────────
    return _emit("document")


def _matches_any(text: str, patterns: list[re.Pattern]) -> bool:
    """Return True if *text* matches any compiled regex pattern."""
    return any(p.search(text) for p in patterns)


def _is_ambiguous(question: str) -> bool:
    """Return True if the question has casual framing but contains clinical
    keywords, suggesting it should still go through retrieval.

    Examples:
        "Hi, what do you know about DOAKs?"  → ambiguous
        "Hello there, when should I pause Rivaroxaban?" → ambiguous
        "Thanks! Can you tell me about Propofol dosing?" → ambiguous
    """
    q_lower = question.lower()

    # Casual opening phrases — allow optional punctuation after the opener
    # (e.g. "Hi,", "Hello there,", "Thanks!")
    casual_openers = [
        r"^(hi|hello|hey|thanks|thank\s*you|good\s+(morning|afternoon|evening)|please|can\s+you|could\s+you|would\s+you)[,!]*\s",
    ]
    has_casual_opener = any(re.search(p, q_lower) for p in casual_openers)

    if not has_casual_opener:
        return False

    # Clinical / medical keywords that indicate a document need
    clinical_keywords = [
        r"\b(doaks?|rivaroxaban|apixaban|dabigatran|edoxaban|warfarin|heparin|clopidogrel)\b",
        r"\b(propofol|fentanyl|midazolam|hydrocortison|dexamethason|prednisolon)\b",
        r"\b(dose|dosage|dosing|mg|mcg|ml|administration|route|frequency)\b",
        r"\b(surgery|pre[- ]?operative|peri[- ]?operative|post[- ]?operative|op\b)",
        r"\b(anaesthesia|anesthesia|narkose|sedation|intubation)\b",
        r"\b(renal|kidney|hepatic|liver|impairment|function|gfr|clearance)\b",
        r"\b(bridging|pausieren|absetzen|pause|stop|discontinue|withhold|restart)\b",
        r"\b(monitoring|monitor|check|test|lab(oratory)?)\b",
        r"\b(guideline|awmf|sop|protocol|recommendation|indication|contraindication)\b",
        r"\b(patient|risk|bleeding|thrombosis|embolism|coagulation)\b",
        r"\b(pregnancy|pregnant|lactation|breast[- ]?feeding|paediatric|pediatric|elderly|geriatric)\b",
    ]

    clinical_count = 0
    for pattern in clinical_keywords:
        if re.search(pattern, q_lower):
            clinical_count += 1

    # ambiguous if there's a casual opener AND at least 1 clinical keyword
    return clinical_count >= 1


def get_casual_response(question: str) -> str:
    """Generate a graceful conversational response for casual queries.

    This does NOT call the LLM — it's deterministic and instantaneous.
    """
    q_lower = question.strip().lower()
    is_german = _looks_german(q_lower)

    if is_german:
        if _matches_any(q_lower, _compiled_greetings):
            return (
                "Hallo! Stellen Sie mir gerne Fragen zu den indexierten "
                "klinischen Leitlinien und Dokumenten."
            )

        if _matches_any(q_lower, _compiled_gratitude):
            return "Gern. Stellen Sie gerne weitere Fragen zu den klinischen Dokumenten."

        if _matches_any(q_lower, _compiled_farewells):
            return "Auf Wiedersehen! Ich helfe gerne wieder bei Fragen zu den Leitlinien."

        if "wie geht" in q_lower or "alles gut" in q_lower:
            return (
                "Mir geht es gut, danke. Ich helfe Ihnen, die indexierten "
                "klinischen Leitlinien zu durchsuchen und Fragen zu beantworten."
            )

        if (
            "was kannst du" in q_lower
            or "was koennen sie" in q_lower
            or "was machst du" in q_lower
        ):
            return (
                "Ich bin ein klinischer Assistent. Ich kann Informationen aus "
                "den indexierten medizinischen Leitlinien und validierten "
                "Annotationen suchen und mit Quellen beantworten."
            )

        if "wer bist du" in q_lower or "was bist du" in q_lower:
            return (
                "Ich bin der klinische Assistent fuer die indexierten UKE "
                "Leitlinien. Ich beantworte Fragen auf Basis der verfuegbaren "
                "klinischen Dokumente und Annotationen."
            )

        return (
            "Hallo! Ich helfe mit Fragen zu den medizinischen Leitlinien und "
            "Dokumenten in der Bibliothek. Was moechten Sie wissen?"
        )

    # Greetings
    greeting_responses = {
        "hi": "Hello! How can I help you with clinical guidelines today?",
        "hello": "Hi there! Feel free to ask me any questions about the clinical documents I have indexed.",
        "hey": "Hi! I'm your clinical assistant. What can I help you with?",
        "good morning": "Good morning! Ready to assist with your clinical questions.",
        "good afternoon": "Good afternoon! How can I help you today?",
        "good evening": "Good evening! Let me know if you have any questions about the guidelines.",
        "morning": "Good morning! What clinical questions can I help with?",
        "afternoon": "Good afternoon! Feel free to ask me about the indexed guidelines.",
        "evening": "Good evening! I'm here to help with your clinical queries.",
    }
    for key, resp in greeting_responses.items():
        if q_lower.startswith(key):
            return resp

    # Gratitude
    if any(q_lower.startswith(w) for w in ("thanks", "thank you", "thx", "cheers", "danke")):
        return "You're welcome! Let me know if you have any other questions."

    # Farewells
    if any(w in q_lower for w in ("bye", "goodbye", "see you", "tschüss", "auf wiedersehen")):
        return "Goodbye! Feel free to come back if you have more questions."

    # How are you
    if "how are you" in q_lower or "how's it going" in q_lower:
        return (
            "I'm doing great, thanks for asking! I'm here to help you search "
            "through clinical guidelines and answer questions about premedication, "
            "anaesthesia, and related topics."
        )

    # What can you do / who are you
    if "what can you do" in q_lower or "what do you do" in q_lower:
        return (
            "I'm a clinical assistant chatbot. I can help you find information in "
            "your indexed medical guidelines and documents. Ask me about drug dosages, "
            "perioperative care, anaesthesia protocols, or any clinical rules that "
            "have been extracted from your uploaded documents."
        )
    if "who are you" in q_lower or "what are you" in q_lower:
        return (
            "I'm the Clinical Assistant, an AI-powered tool that helps you search "
            "through your institution's indexed medical guidelines. I can answer "
            "questions about premedication, anaesthesia, and clinical procedures "
            "based on the documents that have been uploaded."
        )

    # Generic conversational fallback
    return (
        "Hello! I'm your clinical assistant, here to help with questions about "
        "the medical guidelines and documents in your library. What would you "
        "like to know?"
    )


def _looks_german(q_lower: str) -> bool:
    """Best-effort language hint for deterministic casual responses."""
    if re.search(r"[äöüß]", q_lower):
        return True
    german_markers = (
        "hallo",
        "moin",
        "servus",
        "guten morgen",
        "guten tag",
        "guten abend",
        "danke",
        "vielen dank",
        "besten dank",
        "tschüss",
        "tschuss",
        "auf wiedersehen",
        "bis spaeter",
        "bis dann",
        "wie geht",
        "alles gut",
        "was kannst du",
        "was koennen sie",
        "was machst du",
        "wer bist du",
        "was bist du",
        "verstanden",
        "alles klar",
    )
    return any(marker in q_lower for marker in german_markers)
