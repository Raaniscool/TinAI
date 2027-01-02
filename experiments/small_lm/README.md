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

The official dataset card currently lists six text files and a 10-million-token total. It includes spoken dialogue, child-directed speech, books, subtitles, simple encyclopedia text, and Switchboard samples. The dataset card is labelled MIT, but review the card and component-source provenance before redistributing any derived corpus or model.

Install the Hugging Face CLI if it is not already installed, then download the dataset to a local folder:

~~~powershell
python -m pip install -U huggingface_hub
hf download BabyLM-community/BabyLM-2026-Strict-Small --repo-type dataset --local-dir data\raw\BabyLM-2026-Strict-Small
~~~

The official card reports tokens, while the BabyLM track documentation describes a word budget. Do not treat those units as interchangeable. This experiment records its own approximate word counts and tokenizer token counts separately.

The corpus contains dialogue-like material, but it is not a curated assistant-response dataset. Some speech transcripts can be repetitive, interrupted, or incomplete. Keep source names in the manifest and inspect samples before a long training run.

## 3. Prepare train, validation, and test splits

For the BabyLM text files, each non-empty source line is treated as one document. The ordinary document split keeps lines from each file in all three splits:

~~~powershell
python -m experiments.small_lm.data data\raw\BabyLM-2026-Strict-Small --document-mode line --output data\processed\babylm
~~~

For a stricter test of generalization to unseen source files, hold out entire files instead:

~~~powershell
python -m experiments.small_lm.data data\raw\BabyLM-2026-Strict-Small --document-mode line --split-strategy source --output data\processed\babylm-source-holdout
~~~

Source-level splitting requires at least three distinct .txt files. With six source files, the deterministic 90/5/5 target produces four training sources, one validation source, and one test source. The token or word counts will not follow those percentages exactly because the source files differ in size. Treat this as a separate cross-source evaluation condition, not as the same split used in a within-source comparison.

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
- preserves document text and source filenames;
- removes Project Gutenberg wrapper markers when present;
- normalizes line endings and spacing;
- removes exact duplicate normalized documents;
- assigns whole documents to one split;
- writes JSONL files and a manifest with document counts and approximate word counts.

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

If the smoke test is stable, try the full initial model settings:

~~~powershell
python -m experiments.small_lm.train --train data\processed\babylm\train.jsonl --validation data\processed\babylm\validation.jsonl --tokenizer artifacts\babylm\tokenizer.json --output-dir runs\babylm-256 --sequence-length 256 --batch-size 8 --max-steps 1000 --eval-interval 50 --threads 2
~~~

The initial architecture is two Transformer blocks, four attention heads, and width 128. The exact parameter count is printed and saved. Adjust thread count and batch size only after recording a baseline run.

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
