TASK:
Extract explicit visual evidence from the supplied clinical table, figure,
algorithm, checklist, or form. The cropped visual is the primary source. Use
the full-page image only to clarify immediately related headings, labels,
legends, or footnotes. Do not extract content from other parts of the page.

TABLES:
Record one evidence unit per clinically meaningful row or relationship.
Preserve hierarchical row headings, column headings, cell values, units, and
footnote markers together.

FLOWCHARTS:
Record each visible node and arrow, including branch labels. Do not generate
paths; complete paths are derived programmatically.

EXCLUSIONS:
Do not include administrative, bibliographic, decorative, or unrelated
content. Do not add medical interpretations.

DOCUMENT: {document_id}
PAGE: {page}
VISUAL TYPE: {visual_type}
VISUAL CONTEXT: {visual_context}

OUTPUT:
Return only JSON containing the visual evidence units.
