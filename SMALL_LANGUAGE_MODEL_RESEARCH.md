# TinAI small language-generation research session

**Session date:** 2027-01-01  
**Scope:** architecture and corpus research for a small, offline English text generator. This is a design decision memo, not an implementation or a claim that a generator has already been trained.

## 1. Decision summary

The next experiment should be a **small decoder-only Transformer language model trained from scratch**, kept separate from TinAI's desktop application.

The first configuration to test is deliberately small:

| Setting | Initial value |
|---|---:|
| Tokenizer | Byte-level BPE |
| Vocabulary | 2,048 tokens |
| Context window | 256 tokens |
| Transformer blocks | 2 |
| Model width | 128 |
| Attention heads | 4 |
| Feed-forward width | 512 |
| Embeddings | Shared input/output token embeddings |
| Normalization | Pre-LayerNorm |
| Objective | Next-token prediction |
| Expected parameter count | Approximately 0.7 million |

The estimate assumes conventional QKV and output projections, a 4x feed-forward layer, learned position embeddings, and tied token/output embeddings. The implementation must print its exact parameter count rather than trust this estimate.

This is a first learning experiment, not a predicted final architecture. A second, wider configuration should only be tested if the first one learns stable language patterns and the CPU benchmark supports it.

**Why this direction:** TinAI's current Markov baseline predicts from short token histories, while sentence retrieval can only return a sentence already stored in its index. A causal language model learns a probability distribution over the next token given the preceding token sequence. It can therefore produce new sequences rather than choosing a whole stored sentence. This still does not guarantee that a response will answer a question or be factually correct.

## 2. Repository audit

The current main branch is commit 6fdeeee50132b89d2e62611d16b1bcf931e9faca. Main-branch workflow run 101 completed successfully, and release v0.1.101 was published.

The current project contains:

- 21 corpus categories and 78 unique Project Gutenberg books.
- A maximum built-in cap of 8,000 lexical words per book, or 624,000 words before accounting for text that is removed or unusable.
- A format-version-4 model that indexes complete sentences and retains a four-gram Markov generator as a separate baseline.
- A fixed 30-prompt evaluation set and an evaluation script that records exact model outputs.

The recent full-corpus evaluation is a useful warning: TinAI returned a candidate for 9 of the 30 prompts, but only one of those responses was clearly useful. More retrieval matches did not make it a conversational model.

The present data collection includes useful exposition, science, nature, history, dialogue-like educational material, narratives, letters, and other forms of prose. Its main weaknesses for this goal are its limited scale, the age and style of many sources, and the lack of a consistent modern user/assistant response format.

The existing desktop app, model format, training pipeline, and updater should remain unchanged while the generation experiment is developed.

## 3. Architecture comparison

### Four-gram Markov model

**Keep as a baseline.** It is easy to train, small, and fast. It learns local token transitions, but a few-token context is not enough to maintain reliable topic, meaning, or long-range consistency. The user's earlier nonsense outputs are direct evidence that it is not a good default chat generator.

### Complete-sentence retrieval

**Keep as a separate baseline.** It preserves source sentences and avoids inventing word sequences. Its central limitation is that lexical overlap is not the same as understanding or answering. It cannot create a new explanation unless the relevant sentence is already in the library.

### GRU language model

A small GRU is a reasonable alternate experiment. It can learn sequential patterns and carries a recurrent hidden state, and it may be useful if attention is too expensive on the target CPU. Its main trade-off is that training is sequential across time steps, which reduces parallelism. It should be a comparison only after the first model is running, not another architecture to implement at the same time.

### Decoder-only Transformer

**Selected first.** A causal attention mask lets each position use preceding tokens but not future tokens during training. The same next-token objective is used for generation. Training can process positions within a sequence in parallel, although attention cost grows with sequence length. TinyStories is important evidence that a one-block Transformer with fewer than 10 million parameters can produce coherent stories when trained on a carefully controlled, simple-vocabulary dataset. That result does not show that a similarly small model will become a general assistant when trained on a different corpus.

The initial 2-block, 128-wide configuration is much smaller than the roughly 98-million-parameter BabyLM 2026 public baseline checkpoints. It is chosen to make from-scratch CPU experimentation practical, not because 0.7 million parameters is known to be optimal.

## 4. Training-data research

The data is at least as important as the architecture. A small model cannot compensate for a narrow, noisy, repetitive, or mismatched corpus simply by training longer.

### Candidate A: current TinAI Gutenberg library

Use this first as the smallest, already-integrated control corpus. It is human-authored source text and is already cleaned and capped by TinAI's training code.

Its limits should remain explicit:

- At most 624,000 lexical words are available under the current per-book cap.
- Many texts use older vocabulary, punctuation, or writing conventions.
- Narratives and expository prose are not equivalent to modern conversation.
- Ordinary next-token training on books does not by itself teach a model how to respond as an assistant.

Do not add more old books just to increase the count. New text should be selected for a specific gap in the model's language exposure.

### Candidate B: BabyLM 2026 Strict-Small

This is the strongest external corpus candidate found in this session. The official BabyLM 2026 guidelines describe a detoxified Strict-Small data track with a 10-million-word budget. The linked Hugging Face dataset card for BabyLM-community/BabyLM-2026-Strict-Small lists a 10-million-token training dataset, 54.4 MB of files, and an MIT license label. **There is a unit discrepancy between the guidelines' word-budget description and the dataset card's token-count description; verify the actual release's counting convention before recording a budget.**

The dataset card lists this breakdown:

| Source file | Listed tokens |
|---|---:|
| BNC Spoken | 762,073 |
| CHILDES | 2,841,101 |
| Project Gutenberg | 2,557,721 |
| OpenSubtitles | 2,282,877 |
| Simple Wikipedia | 1,531,437 |
| Switchboard | 24,791 |
| **Total** | **10,000,000** |

This is a more varied starting point than TinAI's current library. It includes spoken or dialogue-oriented material, child-directed interaction, classic books, and simpler encyclopedic writing. The balance is not perfect for an assistant: a spoken corpus can contain disfluencies, repeated fragments, incomplete turns, and conversational styles that are not useful as final written replies.

**Data checks required before training:**

1. Read the dataset card, its source notes, and the terms for the component sources. The top-level MIT label is useful metadata, but it should not replace checking provenance and redistribution terms for a public release.
2. Inspect representative samples from every source file. The card describes a detoxification process, but that is not a guarantee that every item is accurate, age-appropriate, or suitable for TinAI.
3. Preserve source and document boundaries. Do not concatenate unrelated source documents into one continuous training sequence.
4. Remove exact and near duplicates across splits.
5. Keep official validation/test material out of training.
6. Record source, license, cleaning rule, and token count for every included text.

**Recommendation:** evaluate this dataset as a separate training condition after the data audit. Do not silently merge it into TinAI's existing production corpus.

### Candidate C: TinyStories

TinyStories is a useful controlled research dataset, not the main conversational corpus. Its paper reports that models below 10 million parameters, including a one-Transformer-block design, can produce fluent and consistent multi-paragraph stories when trained on its specially constructed dataset. The stories were synthetically generated by GPT-3.5 and GPT-4 and deliberately use a small vocabulary.

The public Hugging Face card lists the dataset as English text, 2.12 million training rows, with a CDLA-Sharing-1.0 license. It is valuable for answering a narrow question: can a very small model learn readable sentence and story continuation at all? It is not evidence that the same model can answer factual questions, understand open-ended prompts, or hold a normal conversation. Training primarily on it could also make TinAI overly story-shaped and repetitive.

**Recommendation:** keep TinyStories as an optional, separately labeled fluency experiment. Do not add it to the main conversation corpus by default.

## 5. Tokenization decision

Use **byte-level BPE** rather than a word-only vocabulary or a pure character generator.

- Word-level tokenization is simple but creates unknown-word problems and handles spelling variation poorly.
- Character-level generation avoids a fixed word vocabulary, but it makes the model predict many more time steps for the same amount of text.
- Byte-level BPE learns reusable word pieces while retaining a byte-level fallback for text not seen during tokenizer training.

Start with a 2,048-token vocabulary because the first model is intentionally small. Train the tokenizer only on training partitions. Use the exact same tokenizer for corpus-comparison experiments so tokenization changes do not become a hidden variable.

The tokenizer itself must be saved beside the model. Inference must not need a network connection.

## 6. First experiment specification

Keep the experiment in a new isolated directory, proposed as experiments/small_lm/. It should not import or change the GUI.

Proposed components:

- prepare_data.py: read approved text, retain source/document metadata, clean, deduplicate, and create separate train/validation/test files.
- train_tokenizer.py: train the fixed byte-level BPE tokenizer from the training partition only.
- model.py: define the small causal decoder and print its exact parameter count.
- train.py: train with next-token cross-entropy, save checkpoints and losses, and stop when validation performance stops improving.
- generate.py: load the saved tokenizer and model and generate locally from a supplied text prefix.
- evaluate.py: record fixed prompts, exact outputs, model settings, generation speed, and evaluation scores.
- A local experiment README: exact setup commands, data preparation, CPU options, and reproducible run instructions.

### Initial training controls

Use 256-token sequences, a small batch, and a conservative AdamW learning rate as starting settings. Record the exact settings in each run. These are starting points to test, not guaranteed optimal values.

Begin with a small subset and a short CPU benchmark. Measure:

- training tokens per second;
- seconds per optimizer step;
- CPU memory use;
- validation loss after each checkpoint;
- model file size;
- generation tokens per second.

Do not estimate full-run time from the model's parameter count alone. The target computer's actual CPU performance is unknown until measured.

After the microbenchmark, train the same architecture on the current Gutenberg text and on the audited BabyLM subset. Use the same tokenizer, model size, sequence length, and evaluation prompts. This separates the effect of data from the effect of architecture. Only scale up the model if validation and generation results justify it.

### Sequence boundaries and dialogue format

Every document needs a boundary token so the model does not learn that the end of one unrelated document naturally continues into the start of another. Use explicit end-of-document markers.

For future conversation examples, preserve real speaker turns and mark them with role tokens such as <|user|> and <|assistant|> only when the source truly contains those roles. Do not turn arbitrary book paragraphs into fake assistant answers. A next-token model trained on general prose can learn English continuation, but it does not automatically learn to answer a user.

The first version should focus on readable continuation and prompt-conditioned text. Assistant-style behavior is a later data-format and evaluation problem.

## 7. Evaluation plan

The current 30 TinAI prompts should remain unchanged as one comparison set. They must never be copied into the training material. Add a separate held-out set for the generator, with prompts written independently of all training text.

Evaluate these dimensions separately:

1. **Grammar/readability:** are the sentences understandable and well-formed?
2. **Relevance:** does the output stay on the user's prompt?
3. **Coherence:** do ideas remain consistent across the output?
4. **Completeness:** does it provide a meaningful continuation or response rather than stopping abruptly?
5. **Factual correctness:** are factual statements correct when independently checked?

Record exact generations, not just a score. Use fixed sampling settings and random seeds for comparisons, then run a separate variation test to see whether output quality is stable. Include no-answer or failed generations as failures rather than hiding them.

Also track validation loss/perplexity, but do not treat a lower loss as proof of better conversation. Perplexity is most useful for comparing checkpoints with the same tokenizer and comparable held-out data. Fluency and relevance still need direct evaluation.

A generated answer that sounds polished but is irrelevant or false is not a pass. Do not integrate a model into the app just because it can produce grammatical paragraphs.

## 8. Risks and explicit non-goals

- **Data shortage:** the existing 78-book subset is small for general language modeling. A small model trained on it may memorize style and still generalize poorly.
- **Domain mismatch:** story fluency is not the same task as answering questions or chatting.
- **Source noise:** spoken transcripts can include fillers, transcription errors, and incomplete dialogue. Filtering must be measured rather than indiscriminate.
- **Overfitting:** repeated exposure to a small corpus can improve training loss while making held-out generations worse.
- **False confidence:** next-token prediction does not provide a factuality guarantee or reliable reasoning.
- **Resource uncertainty:** CPU training speed and memory use must be measured on the target computer.
- **No GUI work:** this session does not authorize replacing TinAI's desktop interface or bundling a neural model into the executable.
- **No release:** this design note is not a new TinAI app version.

## 9. Research conclusions and next steps

The research supports a small Transformer as the first generation architecture, with a small GRU kept as a fallback comparison if CPU training is too slow. It supports using a carefully audited, more varied text corpus rather than simply adding more old books. TinyStories is a useful controlled story-generation test; BabyLM 2026 Strict-Small is a stronger general-language candidate, subject to verifying source terms, content quality, and the words-versus-tokens counting convention.

The next implementation session should:

1. Build the isolated data-audit and preprocessing path.
2. Run tokenizer training on training text only.
3. Implement the approximately 0.7M-parameter decoder.
4. Unit-test causal masking, document boundaries, checkpoint save/load, and deterministic evaluation.
5. Run a short CPU benchmark before attempting full training.
6. Compare held-out outputs against the existing retrieval and Markov baselines.

No architectural change belongs in the desktop app until the isolated experiment demonstrates a repeatable improvement.

## Sources consulted

- Eldan and Li, **TinyStories: How Small Can Language Models Be and Still Speak Coherent English?** (2023): https://arxiv.org/abs/2305.07759
- TinyStories dataset card, including synthetic-data description and license metadata: https://huggingface.co/datasets/roneneldan/TinyStories
- BabyLM 2026 overview and data-release summary: https://babylm.github.io/
- BabyLM 2026 guidelines, including the Strict-Small budget and data rules: https://babylm.github.io/guidelines.html
- BabyLM 2026 Strict-Small dataset card and source-token breakdown: https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small
- Hugging Face Tokenizers, tokenization pipeline and byte-level BPE behavior: https://huggingface.co/docs/tokenizers/main/guides/pipeline
- PyTorch TransformerEncoder reference documentation: https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.transformer.TransformerEncoder.html
