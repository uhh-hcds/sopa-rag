"""Visual PDF report for chatbot ground-truth evaluation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_pdf_report(
    path: str | Path,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    """Create a one-page visual PDF summary for an evaluation run."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.pdfgen import canvas
    except ImportError as exc:
        raise RuntimeError(
            "reportlab is required to generate the PDF evaluation report. "
            "Install it with: pip install -r requirements-core.txt"
        ) from exc

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = landscape(A4)
    c = canvas.Canvas(str(output_path), pagesize=(width, height))
    palette = _palette(colors)

    _draw_background(c, width, height, palette)
    _draw_header(c, width, height, summary, palette)

    total = _float(summary.get("mean_auto_rag_reliability_score"))
    retrieval = _float(summary.get("retrieval_hit_rate"))
    citation = _float(summary.get("mean_auto_citation_accuracy"))
    grounding = _float(summary.get("mean_auto_grounding_score"))

    _draw_score_ring(
        c,
        x=width * 0.31,
        y=height * 0.61,
        radius=76,
        value=total,
        label="RAG Reliability",
        subtitle="overall score",
        palette=palette,
        large=True,
    )

    _draw_summary_panel(c, width, height, summary, palette)

    metrics = [
        (
            "Retrieval",
            retrieval,
            "Finds the expected document/page before generation.",
            "Improve ranking and section labels for missed cases.",
        ),
        (
            "Citations",
            citation,
            "Shows document, page, and annotation sources.",
            "Fallback citations reduce missing reference formatting.",
        ),
        (
            "Grounding",
            grounding,
            "Answers stay attached to approved annotation context.",
            "Keep strict annotation-only prompting.",
        ),
    ]

    start_x = width * 0.20
    gap = width * 0.30
    for idx, (label, value, good, improve) in enumerate(metrics):
        _draw_metric_card(
            c,
            x=start_x + idx * gap,
            y=height * 0.25,
            value=value,
            label=label,
            good=good,
            improve=improve,
            palette=palette,
        )

    _draw_footer(c, width, summary, results, palette)
    c.showPage()
    c.save()


def _palette(colors_module: Any) -> dict[str, Any]:
    return {
        "ink": colors_module.HexColor("#17324D"),
        "muted": colors_module.HexColor("#6B7C8F"),
        "line": colors_module.HexColor("#DDE7F0"),
        "soft": colors_module.HexColor("#F5F8FB"),
        "white": colors_module.white,
        "blue": colors_module.HexColor("#0065A8"),
        "green": colors_module.HexColor("#22A06B"),
        "green_soft": colors_module.HexColor("#DFF5EA"),
        "amber": colors_module.HexColor("#F4A62A"),
        "red": colors_module.HexColor("#D64545"),
    }


def _draw_background(c: Any, width: float, height: float, palette: dict[str, Any]) -> None:
    c.setFillColor(palette["soft"])
    c.rect(0, 0, width, height, fill=1, stroke=0)
    c.setFillColor(palette["white"])
    _round_rect(c, 26, 24, width - 52, height - 48, radius=18, fill=1, stroke=0)


def _draw_header(c: Any, width: float, height: float, summary: dict[str, Any], palette: dict[str, Any]) -> None:
    c.setFillColor(palette["blue"])
    _round_rect(c, 26, height - 92, width - 52, 68, radius=18, fill=1, stroke=0)
    c.setFillColor(palette["white"])
    c.setFont("Helvetica-Bold", 22)
    c.drawString(50, height - 58, "Chatbot Ground Truth Evaluation")
    c.setFont("Helvetica", 10)
    c.drawRightString(width - 50, height - 54, f"Top-k {summary.get('top_k', '?')} | {summary.get('created_at', '')}")
    c.drawRightString(width - 50, height - 73, "Source: approved RAG annotations only")


def _draw_summary_panel(c: Any, width: float, height: float, summary: dict[str, Any], palette: dict[str, Any]) -> None:
    x = width * 0.48
    y = height * 0.49
    w = width * 0.40
    h = 150
    c.setFillColor(palette["soft"])
    c.setStrokeColor(palette["line"])
    _round_rect(c, x, y, w, h, radius=12, fill=1, stroke=1)

    bullets = [
        f"{summary.get('answered_cases', 0)}/{summary.get('total_cases', 0)} questions answered with {summary.get('error_cases', 0)} runtime errors.",
        "Score is based equally on retrieval, citation accuracy, and grounding.",
        f"{summary.get('eligible_sources', 0)} eligible annotation sources were indexed from rag_export_ready.",
    ]
    c.setFillColor(palette["ink"])
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x + 22, y + h - 32, "What this score measures")
    c.setFont("Helvetica", 10)
    c.setFillColor(palette["muted"])
    text_y = y + h - 58
    for bullet in bullets:
        c.setFillColor(palette["green"])
        c.circle(x + 27, text_y + 4, 3, fill=1, stroke=0)
        c.setFillColor(palette["ink"])
        _draw_wrapped(c, bullet, x + 40, text_y, w - 62, line_height=13)
        text_y -= 36


def _draw_metric_card(
    c: Any,
    *,
    x: float,
    y: float,
    value: float,
    label: str,
    good: str,
    improve: str,
    palette: dict[str, Any],
) -> None:
    card_w = 196
    card_h = 188
    left = x - card_w / 2
    c.setFillColor(palette["soft"])
    c.setStrokeColor(palette["line"])
    _round_rect(c, left, y - 76, card_w, card_h, radius=14, fill=1, stroke=1)
    _draw_score_ring(
        c,
        x=x,
        y=y + 44,
        radius=42,
        value=value,
        label=label,
        subtitle="",
        palette=palette,
        large=False,
    )
    c.setFont("Helvetica", 8.5)
    c.setFillColor(palette["muted"])
    _draw_wrapped(c, good, left + 18, y - 12, card_w - 36, line_height=10.5)
    c.setFillColor(palette["ink"])
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(left + 18, y - 42, "Next improvement:")
    c.setFillColor(palette["muted"])
    c.setFont("Helvetica", 8.3)
    _draw_wrapped(c, improve, left + 18, y - 55, card_w - 36, line_height=10.5)


def _draw_score_ring(
    c: Any,
    *,
    x: float,
    y: float,
    radius: float,
    value: float,
    label: str,
    subtitle: str,
    palette: dict[str, Any],
    large: bool,
) -> None:
    value = max(0.0, min(value, 1.0))
    line_width = 13 if large else 9
    c.setLineWidth(line_width)
    c.setStrokeColor(palette["line"])
    c.circle(x, y, radius, fill=0, stroke=1)
    c.setStrokeColor(_score_color(value, palette))
    c.arc(
        x - radius,
        y - radius,
        x + radius,
        y + radius,
        startAng=90,
        extent=-360 * value,
    )
    c.setLineWidth(1)

    c.setFillColor(palette["ink"])
    c.setFont("Helvetica-Bold", 28 if large else 18)
    c.drawCentredString(x, y + (4 if large else 2), f"{round(value * 100):.0f}%")
    c.setFont("Helvetica-Bold", 11 if large else 9)
    c.drawCentredString(x, y - (28 if large else 21), label)
    if subtitle:
        c.setFont("Helvetica", 8.5)
        c.setFillColor(palette["muted"])
        c.drawCentredString(x, y - 43, subtitle)


def _draw_footer(c: Any, width: float, summary: dict[str, Any], results: list[dict[str, Any]], palette: dict[str, Any]) -> None:
    issues = summary.get("retrieval_issue_counts") or {}
    issue_text = ", ".join(f"{key}: {value}" for key, value in issues.items()) or "No retrieval miss category recorded"
    c.setFont("Helvetica", 8)
    c.setFillColor(palette["muted"])
    c.drawString(46, 38, f"Lowest-score cases are available in results.csv and report.md. Retrieval audit: {issue_text}.")
    c.drawRightString(width - 46, 38, f"Generated from {len(results)} evaluated Q&A cases")


def _score_color(value: float, palette: dict[str, Any]) -> Any:
    if value >= 0.90:
        return palette["green"]
    if value >= 0.75:
        return palette["amber"]
    return palette["red"]


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _round_rect(c: Any, x: float, y: float, w: float, h: float, radius: float, *, fill: int, stroke: int) -> None:
    c.roundRect(x, y, w, h, radius, fill=fill, stroke=stroke)


def _draw_wrapped(c: Any, text: str, x: float, y: float, width: float, *, line_height: float) -> None:
    words = str(text).split()
    line = ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if c.stringWidth(candidate, c._fontname, c._fontsize) <= width:
            line = candidate
            continue
        if line:
            c.drawString(x, y, line)
            y -= line_height
        line = word
    if line:
        c.drawString(x, y, line)
