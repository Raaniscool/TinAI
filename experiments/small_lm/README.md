# TinAI small language model experiment

This directory contains an isolated, offline-capable language-generation experiment. It does not change the TinAI desktop application, its model format, its updater, or the existing corpus trainer.

The first model is a small decoder-only Transformer trained from scratch with next-token prediction. It is an experiment in learning readable continuations, not a claim of understanding, reliable reasoning, or factual accuracy.

## 1. Environment

Use Python 3.10 or newer. On a CPU-only Windows machine, create a separate virtual environment so the experiment's dependencies do not alter the desktop app environment.

PowerShell or Command Prompt:

~~~powershell
py -3.12 -m venv .venv-small-lm
.venv-small-lm\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/small_lm/requirements.txt
~~~

The PyTorch command above selects the official CPU wheel index. Check the current PyTorch installation page if the supported Python or wheel command changes.

## 2. Get text files

The experiment does not download training material automatically. This keeps source selection, license review, and the actual training inputs explicit.

### Option A: current TinAI source texts

Use the local plain-text books already downloaded by TinAI. They are often under %LOCALAPPDATA%\TinAI\data\raw or the project data directory, depending on the earlier training setup. Pass the directory containing those .txt files to the preparation script.

### Option B: BabyLM 2026 Strict-Small

This is the first external corpus audited for TinAI. The [2026 dataset card](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small) lists six text files and labels their combined count as 10,000,000 tokens. The [BabyLM 2026 guidelines](https://babylm.github.io/guidelines.html) describe Strict-Small as a 10-million-word budget.

The pinned snapshot was downloaded and measured with TinAI's streaming source-audit script. It contains **exactly 10,000,000 whitespace-delimited words** across 1,104,106 non-empty physical lines and 54,399,840 bytes. The per-file measured whitespace-word totals match the dataset card's listed figures exactly. This is a measured word count, not a count from TinAI's BPE tokenizer.

| Source file | Measured whitespace words | Material type |
|---|---:|---|
| `bnc_spoken.train.txt` | 762,073 | Spoken British English |
| `childes.train.txt` | 2,841,101 | Child-directed speech |
| `gutenberg.train.txt` | 2,557,721 | Books and prose |
| `open_subtitles.train.txt` | 2,282,877 | Scripted dialogue |
| `simple_wiki.train.txt` | 1,531,437 | Simple encyclopedia text |
| `switchboard.train.txt` | 24,791 | Telephone conversation |
| **Total** | **10,000,000** | |

The dataset card labels these numbers as *tokens*, but TinAI independently counted them as whitespace-delimited words in this exact snapshot. Do not reuse that figure as a BPE-token total. The actual TinAI BPE count must be measured after tokenizer training.

The dataset card is labelled MIT and describes a pretraining-data decontamination process. Keep the card and source provenance with the experiment. The single top-level license label is not a substitute for reviewing component-source terms before public redistribution. Do not commit or bundle the raw corpus files in TinAI releases.

Install the Hugging Face CLI if it is not already installed, then download the dataset to a local folder:

~~~powershell
python -m pip install -U huggingface_hub
hf download BabyLM-community/BabyLM-2026-Strict-Small --repo-type dataset --revision c92ab16b4f08858304b0815706065b3354d8fc0a --local-dir data\raw\BabyLM-2026-Strict-Small
~~~

The source audit for this snapshot passed with all six expected files present, no extra `.txt` files, no blank lines, and no invalid UTF-8 lines. The workflow used to download and audit the pinned snapshot is [BabyLM Source Audit run #2](https://github.com/Raaniscool/TinAI/actions/runs/53230959761). It uploads only the JSON audit report; the raw source files are not committed to TinAI.

To reproduce the source audit locally:

~~~powershell
python -m experiments.small_lm.audit_babylm_sources data\raw\BabyLM-2026-Strict-Small --revision c92ab16b4f08858304b0815706065b3354d8fc0a --output runs\babylm-source-audit.json
~~~

The report records the six expected filenames, SHA-256 hashes, byte sizes, UTF-8 validity, physical line counts, whitespace-word counts, and line-length statistics. It does not print source text or modify the files. The snapshot is pinned to immutable Hugging Face revision `c92ab16b4f08858304b0815706065b3354d8fc0a`; the hashes identify the exact downloaded files.

This is a broad English pretraining corpus, not a curated assistant-response dataset. Spoken transcripts may contain disfluencies, interruptions, repetitions, and incomplete utterances. The audit confirms file shape and encoding, not the semantic quality or provenance of every line. Preserve each physical line as its own training record and inspect examples from every source before making claims about the dataset's content.

## 3. Prepare train, validation, and test splits

For the first training run, use the sequential split. It holds out contiguous tails from each source file for validation and test rather than randomly mixing neighboring lines across all partitions:

~~~powershell
python -m experiments.small_lm.data data\raw\BabyLM-2026-Strict-Small --document-mode line --min-characters 1 --split-strategy sequential --output data\processed\babylm
~~~

The `line` option treats each non-empty physical line as one record. Use `--min-characters 1` so valid one-character utterances such as “I” and “a” are retained instead of being dropped by the default threshold. The audit found 1,104,106 non-empty records, ranging from an average of about 5 words per line in CHILDES and OpenSubtitles to about 43 in Gutenberg. Sequential splitting retains the original order within each source and assigns the final contiguous portions to validation and test. This reduces leakage from adjacent lines, although it cannot guarantee that original long-form documents or conversations do not span separated source records.

Also create a whole-source-file holdout as a separate cross-domain diagnostic:

~~~powershell
python -m experiments.small_lm.data data\raw\BabyLM-2026-Strict-Small --document-mode line --split-strategy source --output data\processed\babylm-source-holdout
~~~

With the current six filenames and seed 17, source mode assigns BNC Spoken, CHILDES, Gutenberg, and Switchboard to training; OpenSubtitles to validation; and Simple Wikipedia to test. Based on the dataset card's reported counts, that is 6,185,686 reported tokens for training (61.9%), 2,282,877 for validation (22.8%), and 1,531,437 for test (15.3%). Those are dataset-card counts, not TinAI BPE counts. Source holdout deliberately tests transfer to unseen domains, but it gives the model less training text and makes validation/test each represent only one domain. It must not replace the mixed-source document split as the sole evaluation.

Compare both split conditions separately. Never combine their validation losses or scores into one number. The source-level split is an out-of-domain diagnostic; the sequential split is an in-domain chronological holdout. The sequential split is the primary first-run condition.

For a directory containing one book per .txt file, use file mode so each entire book stays in exactly one split:

~~~powershell
python -m experiments.small_lm.data path\to\book_texts --document-mode file --output data\processed\books
~~~

This produces a stricter book-level holdout. Paragraph mode is useful for very large single documents, but paragraphs from the same source book can then appear in different splits.

### Audit the prepared corpus

Run the audit before training:

~~~powershell
python -m experiments.small_lm.audit_data data\processed\babylm-source-holdout --output runs\babylm-source-holdout\dataset-audit.json
~~~

After training the tokenizer, rerun it with `--tokenizer artifacts\babylm\tokenizer.json` to record exact BPE-token counts. The audit reports per-source document and word counts, file hashes, split overlap, duplicate document IDs, and exact normalized-text duplicates. It does not print raw text, change the splits, or detect near-duplicates. A warning exit means inspect the report before training.

The preparation step:
- preserves document text, source filenames, and each source record's position;
- removes Project Gutenberg wrapper markers when present;
- normalizes line endings and spacing;
- removes exact duplicate normalized records;
- assigns whole records to one split;
- retains source order in sequential mode;
- writes JSONL files and a manifest with document counts and approximate word counts.

During training, the loader packs successive records from the same source into fixed-length token windows. Each record still receives explicit begin/end markers, and a window never crosses from one source file into another. This avoids padding every short line to a full sequence length while preserving record boundaries.

Near-duplicate detection is not implemented yet. File mode is the recommended setting when there is one book per file. Paragraph mode can split passages from the same book across train and evaluation, so do not call that a fully independent book-level test.

The preparation command fails rather than silently continuing when it cannot form all three splits.

## 4. Train the tokenizer

The byte-level BPE tokenizer is trained only from the training JSONL:

~~~powershell
python -m experiments.small_lm.train_tokenizer --training-jsonl data\processed\babylm\train.jsonl --output-dir artifacts\babylm --vocab-size 2048
~~~

It saves tokenizer.json and tokenizer_config.json. Validation and test text are never passed to tokenizer training.

## 5. Run a small CPU benchmark first

Start with only a small number of documents, a shorter context, and 20 optimizer steps:

~~~powershell
python -m experiments.small_lm.train --train data\processed\babylm\train.jsonl --validation data\processed\babylm\validation.jsonl --tokenizer artifacts\babylm\tokenizer.json --output-dir runs\cpu-smoke --limit-train-documents 500 --limit-validation-documents 100 --sequence-length 64 --batch-size 4 --max-steps 20 --eval-interval 10 --threads 2
~~~

This is a pipeline and speed smoke test, not enough training to judge language quality. Check runs/cpu-smoke/metrics.json for:
- parameter count and model settings;
- training tokens per second excluding validation, plus wall-clock tokens per second including validation;
- sampled validation loss;
- process resident-memory snapshot after training when psutil is available.

The memory field is a post-training resident-memory snapshot, not a measured peak. Do not describe it as peak RAM use.

The CI workflow also runs a synthetic-token microbenchmark on the full 691,712-parameter configuration:

~~~powershell
python -m experiments.small_lm.cpu_benchmark --steps 10 --warmup-steps 2 --batch-size 2 --sequence-length 256 --threads 2 --output runs\cpu-benchmark.json
~~~

This measures model compute only. It uses random token IDs and excludes text loading, tokenization, and corpus iteration. It is useful for a first CPU hardware comparison but is not a language-quality test or a full-run time prediction. The GitHub Actions benchmark artifact reflects the hosted Windows runner, not your own computer.

If the smoke test is stable, try a short initial training run:

~~~powershell
python -m experiments.small_lm.train --train data\\processed\\babylm\\train.jsonl --validation data\\processed\\babylm\\validation.jsonl --tokenizer artifacts\\babylm\\tokenizer.json --output-dir runs\\babylm-256 --sequence-length 256 --batch-size 8 --max-steps 1000 --eval-interval 50 --threads 2
~~~

This 1,000-step run processes at most about 2.05 million target-token slots, so it is a short learning diagnostic, not a full pass over the BabyLM training split. It may revisit blocks if the loader cycles. Check the recorded valid-token count, padding fraction, and validation curve before choosing a longer schedule. The initial architecture is two Transformer blocks, four attention heads, and width 128. The exact parameter count is printed and saved. Adjust thread count and batch size only after recording a baseline run.

## 6. Generate and evaluate

Generate a continuation locally:

~~~powershell
python -m experiments.small_lm.generate "Why do plants need sunlight?" --checkpoint runs\babylm-256\model.pt --tokenizer artifacts\babylm\tokenizer.json
~~~

Run the unchanged 30-prompt TinAI comparison set:

~~~powershell
python -m experiments.small_lm.evaluate --checkpoint runs\babylm-256\model.pt --tokenizer artifacts\babylm\tokenizer.json --output runs\babylm-256\evaluation.json
~~~

The report records exact generations, response time, and sampling settings. It does not automatically grade relevance or truth. Score grammar, relevance, coherence, completeness, and factual correctness separately. Keep the fixed prompts and all evaluation outputs out of training data.

## 7. Experiment safeguards

- Keep this experiment isolated from tinai.py and tinai_gui.py.
- Do not merge validation or test data into the tokenizer or training set.
- Do not concatenate unrelated source documents without an explicit end-of-document boundary.
- A lower validation loss does not prove useful chat behavior.
- A fluent but irrelevant or false answer is not a successful answer.
- Compare against the current sentence retriever and four-gram baseline using identical prompts.
- Do not integrate or release the neural model until repeatable held-out results are better.


## 8. Supervised chat fine-tuning

The first BabyLM run showed why general text pretraining is not enough: the model learned next-token statistics but did not produce useful answers to chat prompts. TinAI now has a separate supervised chat stage built around the English, reviewed, non-synthetic assistant responses in OpenAssistant OASST1.

The OASST1 preparation script reconstructs bounded parent context and creates examples that end at an assistant reply. It assigns whole conversation trees to train, validation, or test, so sibling replies cannot leak across splits. The prepared JSONL contains both a readable text form and structured `messages` for the fine-tuning loader. The held-out test split must remain unused during training and tuning.

Download the pinned source and prepare the splits:

~~~powershell
hf download OpenAssistant/oasst1 2023-04-12_oasst_ready.messages.jsonl.gz --repo-type dataset --revision fdf72ae0827c1cda404aff25b6603abec9e3399b --local-dir data/raw/oasst1
python -m experiments.small_lm.prepare_oasst data/raw/oasst1/2023-04-12_oasst_ready.messages.jsonl.gz --output data/processed/oasst1 --max-context-messages 8
python -m unittest test_oasst test_chat_train -v
~~~

Fine-tune the BabyLM checkpoint. The loss is applied only to assistant answer text and assistant end tokens. User messages remain in the input as context but are masked from the objective:

~~~powershell
python -m experiments.small_lm.train_chat --train data/processed/oasst1/train.jsonl --validation data/processed/oasst1/validation.jsonl --tokenizer artifacts/babylm/tokenizer.json --init-checkpoint runs/babylm-256/model.pt --output-dir runs/oasst-chat --sequence-length 256 --batch-size 8 --max-steps 3000 --eval-interval 250 --threads 2
~~~

Try a chat-formatted prompt:

~~~powershell
python -m experiments.small_lm.generate "What is a peninsula?" --chat --checkpoint runs/oasst-chat/model.pt --tokenizer artifacts/babylm/tokenizer.json
~~~

Evaluate the unchanged prompt set using the same chat format:

~~~powershell
python -m experiments.small_lm.evaluate --checkpoint runs/oasst-chat/model.pt --tokenizer artifacts/babylm/tokenizer.json --output runs/oasst-chat/evaluation.json --chat-format
~~~

A lower assistant-only validation loss is useful training evidence, not proof of coherent, relevant, or factual answers. Keep the model isolated from the desktop application until exact held-out outputs are reviewed.
