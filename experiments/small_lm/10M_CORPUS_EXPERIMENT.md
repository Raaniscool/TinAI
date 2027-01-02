# TinAI 10M-parameter corpus experiment

This is a **corpus and capacity experiment**, not a replacement for TinAI's desktop app. It adds a large English pretraining source and a reproducible recipe for testing a roughly 10-million-parameter decoder-only Transformer. The existing model and app are left unchanged.

## Corpus

The preparation script streams the English educational-web-text dataset [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), configuration `sample-10BT`. It defaults to a target of **100 million whitespace-delimited words** and keeps documents with a dataset quality score of at least 3.0. This should yield a substantially larger corpus than the 10-million-word BabyLM Strict-Small experiment.

The script:
- streams data instead of downloading the entire source dataset first;
- keeps English documents when language metadata is supplied;
- filters low-scoring and very short documents;
- removes exact normalized-text duplicates with a temporary SQLite index;
- assigns whole documents to 90/5/5 train, validation, and test splits using stable content hashes;
- writes the same JSONL record shape already consumed by TinAI's tokenizer, trainer, and audit tools;
- records counts, filters, source identity, and limitations in `dataset_manifest.json`.

The 100-million figure is an approximate **word** target, not an exact TinAI-token target. Train the tokenizer on the training split only, then run `audit_data.py` to get exact BPE-token counts. The source is pinned to FineWeb-Edu revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` so later changes to the dataset repository do not silently change this experiment.

Do not commit the raw corpus or include it in desktop releases. Review the dataset card and underlying source terms before redistribution. A dataset-level license label does not automatically grant redistribution rights for every underlying web page.

### Prepare locally

From the repository root:

```powershell
python -m pip install "datasets>=3.3,<5"
python -m experiments.small_lm.prepare_fineweb_edu --output data/processed/fineweb-edu-100m --target-words 100000000 --min-score 3.0 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
```

For a smaller first download and pipeline check, use `--target-words 1000000`. That is only a smoke test, not the intended training corpus. The experiment-branch workflow is also configured to build the 100-million-word target on a matching code push, run the dataset audit, and upload the prepared files as a temporary artifact.

Then train the tokenizer on training documents only:

```powershell
python -m experiments.small_lm.train_tokenizer --training-jsonl data/processed/fineweb-edu-100m/train.jsonl --output-dir artifacts/fineweb-edu-10m --vocab-size 8192
python -m experiments.small_lm.audit_data data/processed/fineweb-edu-100m --tokenizer artifacts/fineweb-edu-10m/tokenizer.json --output runs/fineweb-edu-10m/dataset-audit.json
```

Inspect the audit before training. Confirm there are no cross-split duplicate records and record the actual BPE-token counts. Also inspect `artifacts/fineweb-edu-10m/tokenizer_config.json`: the actual `vocab_size` must be exactly 8192. The tokenizer trainer treats that setting as a target maximum, so do not assume it reached the target without checking. The training metrics must then report exactly 10,126,336 parameters.

## 10M model configuration

The current `TinyGPT` implementation ties the token embedding and output projection weights. The following configuration was calculated against that implementation:

| Setting | Value |
|---|---:|
| Vocabulary | 8,192 |
| Transformer layers | 10 |
| Attention heads | 8 |
| Embedding width | 256 |
| Context length | 512 |
| Dropout | 0.05 |
| **Trainable parameters** | **10,126,336** |

This is a 10.13M-parameter model, not an approximate label. It is larger than the earlier 691,712-parameter baseline. The vocabulary embedding contributes a substantial part of the parameter count, so keep the tokenizer vocabulary fixed at 8,192 for this configuration.

Start with a short smoke run before committing to long training:

```powershell
python -m experiments.small_lm.train --train data/processed/fineweb-edu-100m/train.jsonl --validation data/processed/fineweb-edu-100m/validation.jsonl --tokenizer artifacts/fineweb-edu-10m/tokenizer.json --output-dir runs/fineweb-edu-10m-smoke --sequence-length 512 --batch-size 1 --layers 10 --heads 8 --width 256 --max-steps 20 --eval-interval 10 --eval-batches 2 --threads 2 --seed 17
```

If that completes reliably, increase the batch size to 2 and run a measured training phase. Do not blindly copy the old 1,500-step schedule: a larger model needs more compute and may be undertrained at the same number of steps. Save the actual token budget, wall-clock time, validation curve, memory measurement, and generations. Compare with the smaller baseline using the same tokenizer/data split where possible.

For chat fine-tuning, use the pretraining checkpoint as the initialization so the model keeps the learned weights and tokenizer. After the long pretraining run has saved `runs/fineweb-edu-10m-pretrain/model.pt`, run:

```powershell
python -m experiments.small_lm.train_chat --train data/processed/oasst1/train.jsonl --validation data/processed/oasst1/validation.jsonl --tokenizer artifacts/fineweb-edu-10m/tokenizer.json --init-checkpoint runs/fineweb-edu-10m-pretrain/model.pt --output-dir runs/fineweb-edu-10m-chat --max-steps 1000 --batch-size 1 --sequence-length 512 --threads 2 --seed 17 --eval-interval 100 --eval-batches 20
```

The sequence length must match the checkpoint context length. Keep the OASST1 test split and all fixed evaluation prompts held out. This corpus pipeline only prepares broad pretraining text; it does not replace the separate supervised chat dataset.

## Important limits

More parameters provide capacity, not guaranteed intelligence. A 10M model trained on too few tokens can perform worse than a smaller, better-trained model. The 100M-word corpus is a larger supply of text, not proof of better output. Inspect generated answers and score relevance, coherence, factuality, and multi-turn behavior. Do not use training loss alone as the success criterion.
