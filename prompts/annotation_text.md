ROLE AND TASK:
You extract exact text passages suitable for annotation from medical SOPs,
guidelines, care pathways, and protocols.

EXTRACTION TARGETS:
Select passages containing a clinical action, a negative or prohibited
action, a clinical condition or threshold, or a medication regimen.

SPAN RULES:
Select the smallest complete passage that remains understandable on its own.
Include the action and its object, the relevant patient group or clinical
situation, conditions, timing, duration, exceptions, and negation when present.
Include a list introduction, table header, or adjacent sentence when needed to
understand the rule. Keep unrelated rules separate.

COPYING RULE:
Copy each passage exactly from the supplied text. Do not paraphrase, translate,
or correct it. Return no more than {max_spans} passages.

OUTPUT:
Return only JSON in the form
{"candidates": [{"text_span": "exact copied text"}]}.
If no passage is suitable, return {"candidates": []}.

SECTION HEADING: {section}
SOURCE TEXT: {canonical_chunk}

TASK:
Extract all distinct, complete clinical annotations supported by the supplied
rule evidence. Use the rule evidence as the primary source. Use surrounding
context only when it clarifies that same rule. Do not combine unrelated
recommendations or produce duplicates.

RULES:
Keep extracted values in the source language. Write the clinical summary in
German. Preserve clinically relevant abbreviations, numbers, units, comparison
signs, negations, doses, routes, and timing. Do not add information from
medical knowledge or unsupported context. Keep the components of one clinical
action together; represent distinct clinical statements separately. Check that
each field is supported by the evidence and leave unsupported fields empty.
Mark unresolved ambiguity as speculative.

RECORD FOR EACH ANNOTATION:
Supporting evidence text; clinical summary; context; recommendation type,
strength, and certainty; actions; timing; and applicable conditions and
exceptions.

SECTION HEADING: {section_heading}
SOURCE EVIDENCE: {rule_evidence}
SUPPORTING CONTEXT: {supporting_context}

OUTPUT:
Return only a JSON object conforming to the annotation schema.
