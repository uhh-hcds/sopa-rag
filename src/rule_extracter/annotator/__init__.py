from .schemas import (
    AnnotationDraft,
    CandidateActions,
    CandidateContext,
    CandidateLogic,
    CandidateRecommendation,
    CandidateTiming,
    FinalAnnotation,
    SourceRecord,
    SpanCandidate,
    SpanCandidateBatch,
    VisualAnnotationBatch,
    VisualAnnotationDraft,
    VisualContextBundle,
    VisualEvidenceBatch,
    VisualEvidenceUnit,
    VisualPlaceholder,
)

__all__ = [
    "AnnotationDraft",
    "annotate",
    "run_pipeline",
    "CandidateActions",
    "CandidateContext",
    "CandidateLogic",
    "CandidateRecommendation",
    "CandidateTiming",
    "FinalAnnotation",
    "SourceRecord",
    "SpanCandidate",
    "SpanCandidateBatch",
    "VisualAnnotationBatch",
    "VisualAnnotationDraft",
    "VisualContextBundle",
    "VisualEvidenceBatch",
    "VisualEvidenceUnit",
    "VisualPlaceholder",
]


def __getattr__(name: str):
    if name in {"annotate", "run_pipeline"}:
        from .pipeline import annotate, run_pipeline

        return {"annotate": annotate, "run_pipeline": run_pipeline}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
