# Prompts

This folder contains the prompt templates used in the project.

- [`annotation_text.md`](annotation_text.md): selects source passages and extracts structured annotations from text.
- [`annotation_visual.md`](annotation_visual.md): extracts evidence from tables and figures and converts it into annotations.
- [`clinical_qa.md`](clinical_qa.md): instructs the clinical QA model to answer from retrieved annotations and cite them.
- [`no_context_generation.md`](no_context_generation.md): generates baseline answers without retrieved guideline evidence.
- [`answer_judge.md`](answer_judge.md): scores generated answers against the reference answers.
