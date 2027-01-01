# TinAI first-month development target

## The target

The first-month goal is a **small, offline English-producing prototype** that can handle a defined set of ordinary conversational prompts and simple information questions with readable grammar and measurable relevance.

This is a development target, not a guarantee that TinAI will become a general-purpose assistant in 30 days. Human-level conversation, reliable reasoning, factual accuracy, and long-term memory are not assumed. The project must earn each capability through held-out tests.

## What counts as success

A month-one build should:

1. Produce complete, readable English responses on common prompts rather than disconnected word chains.
2. Stay relevant to the user's main request on a held-out evaluation set, including prompts that do not reuse exact training phrases.
3. Avoid presenting a keyword match as an answer when it does not actually answer the question. A clear no-answer response is preferable to an unrelated sentence.
4. Run locally without a network connection after the model and corpus are installed.
5. Have measured startup time, per-response latency, model size, and memory use on the target computer.
6. Preserve the current sentence retriever and four-gram Markov generator as baselines so improvements can be compared rather than guessed.

The evaluation must report grammar/readability, relevance, completeness, coherence, and factual correctness separately. A response that sounds fluent but is wrong must not receive a factuality pass.

## Development sequence

### Days 1–7: establish a trustworthy baseline

- Train the new complete-sentence index from the existing human-authored corpus.
- Run the fixed 30-prompt evaluation set and save every result.
- Audit failures by type: no match, keyword-only match, wrong sense, incomplete source sentence, poor grammar, outdated wording, or factual error.
- Fix indexing and ranking defects only when a test demonstrates the defect.
- Keep the Markov model separate and measure its results against the sentence retriever.

### Days 8–14: improve retrieval without hiding its limits

- Test normalization for punctuation, apostrophes, plurals, and common inflections.
- Compare exact-word, phrase, character n-gram, and lightweight subword matching.
- Check corpus duplicates, sentence boundaries, book metadata, and obsolete or misleading material.
- Split evaluation by source book and create prompts that are not copied from training passages.
- Measure false matches as well as useful matches. Higher recall is not an improvement if unrelated sentences are returned.

### Days 15–21: test actual language generation

- Build and benchmark at least one small local generation baseline that can learn word order and produce text not copied from a single source sentence.
- Compare CPU training and inference cost against quality. Do not assume a larger model is better.
- Keep training, validation, and evaluation material separated by source so near-duplicate passages do not leak into the test set.
- Reject a generator that produces fluent-looking but mostly irrelevant text, memorized fragments, or unstable output.

### Days 22–30: combine only what passes

- Compare the best generator with sentence retrieval on the same held-out prompts.
- Use retrieval as a fallback only when its match is demonstrably relevant; never append a retrieved opening to an unrelated generated continuation.
- Check offline operation and resource use on the target Windows computer.
- Integrate the best-performing path into the desktop program only after the core tests pass.
- Publish a build with its measured limitations and evaluation results, not a claim that it understands everything.

## Non-negotiable research rules

- Never add the fixed evaluation prompts or their reference answers to training data.
- Keep at least one held-out evaluation set that is not used while tuning.
- Record exact outputs and the model/corpus version for each run.
- Do not tune to a single example such as "Hello" and then call the whole system conversational.
- Do not claim semantic understanding, reasoning, or factual reliability from keyword overlap.
- Do not ship an update just because the executable builds. Passing unit tests and demonstrating better responses are separate requirements.

## Current starting point

The current chat path is moving to complete-sentence retrieval: it will return one full sentence from the indexed source corpus instead of generating a sentence by stitching together Markov transitions. This is a safer baseline because the output remains an intact source sentence, but it is still extractive and can choose a sentence that shares words with a prompt without answering it.

The four-gram generator remains a separately callable experiment. The next major milestone after the retriever is a small language-generation baseline and a held-out comparison.