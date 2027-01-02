# TinAI English diagnostics: context and structure

Status: first diagnostic-set draft. These examples are evaluation-only and must not be added to any training split.

## Purpose

This set checks a few foundations that ordinary next-token loss does not directly demonstrate:
- context-sensitive word meaning;
- who did what to whom;
- negation, tense, agreement, and question type;
- modifier and preposition relations;
- cautious, text-supported inference, reference, and event order.

It is a diagnostic, not a complete measure of language understanding. A model may score well by memorizing patterns, and a small score does not prove broad reasoning ability.

## Dataset

Machine-readable probes are in `experiments/small_lm/language_probes.jsonl`. Each line is one JSON object with:
- `id`: stable probe identifier;
- `type`: diagnostic category;
- `context`: sentence or short passage;
- `focus`: target phenomenon;
- `expected`: intended interpretation;
- `contrast`: a contrast sentence that changes or clarifies the interpretation.

The file contains 24 probes: 10 word-sense, 10 grammar/structure, and 4 inference/reference probes.

## Scoring plan

Do not score a free-form generated paragraph by keyword matching alone. For human review, assign each item:
- 0: incorrect, unrelated, or contradicts the context;
- 1: partly correct but misses an important distinction;
- 2: captures the intended distinction accurately.

Report category scores separately, plus the total. Keep the raw model output beside every score. Mark uncertain or genuinely ambiguous items rather than forcing a grade.

For a future automatic model comparison, use a separately validated candidate-continuation likelihood test. Score complete alternatives under the same prefix, normalize by continuation token count, and inspect tokenization boundaries carefully. Do not call a likelihood preference proof of understanding.

## Controls and leakage prevention

- Keep this file outside all training folders and tokenizer-training inputs.
- Never tune on these exact probes and then report the same score as held-out performance.
- If examples are used for development, create a new held-out set before claiming generalization.
- Keep the model checkpoint, tokenizer, generation settings, and exact output together with each report.
- Include a baseline (for example, a simple frequency or retrieval baseline) and compare the same prompts.
- Review whether each expected answer is genuinely supported by the context. The coreference probe deliberately flags an ambiguity rather than pretending the pronoun has one certain reading.

## Limitations

This is a small starter set, not a standardized benchmark. It is authored for TinAI development and has no external validation. It does not test broad factual knowledge, long-context reasoning, dialogue memory, or robust language generation. Add examples only with clear labels, reviewable answers, and a separate leakage-safe split.
