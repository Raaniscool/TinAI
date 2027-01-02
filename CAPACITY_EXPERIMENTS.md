# TinAI capacity comparison, January 2027

## Goal

Identify whether vocabulary size, model capacity, and the proposed longer context improve actual English generation. The existing 691,712-parameter checkpoint remains untouched as a historical reference. The comparison runs a fresh matched-budget control plus three variants.

## Experiment matrix

All four variants start from random weights and use the same pinned BabyLM source files, the same sequential source-preserving train/validation/test split, the same OASST1 conversation-tree split, seed 17, and the same prompt sets.

| Variant | BPE vocabulary | Layers | Heads | Width | Context | Batch | Main question |
|---|---:|---:|---:|---:|---:|---:|---|
| Control | 2,048 | 2 | 4 | 128 | 256 | 8 | Matched small-model baseline |
| A | 8,192 | 2 | 4 | 128 | 256 | 8 | Does a larger vocabulary help? |
| B | 2,048 | 4 | 8 | 256 | 256 | 8 | Does more model capacity help? |
| C | 8,192 | 4 | 8 | 256 | 512 | 4 | Does the combined larger model, vocabulary, and context help? |

The batch/context product is 2,048 input tokens per update for every variant. Each variant receives 1,500 pretraining updates and 1,500 chat fine-tuning updates. These are deliberately bounded pilot runs, not claims of compute-optimal training. Actual non-padding and assistant-supervised token counts are recorded in the artifacts.

A versus Control isolates vocabulary size at the small architecture. B versus Control tests the larger architecture at the original vocabulary and context. C is a combined configuration, so a win by C alone cannot prove that longer context, rather than vocabulary or capacity, caused the improvement. A later context-only ablation would be needed for that attribution.

## Data and leakage controls

- Tokenizers are trained only on the BabyLM training split for their own variant.
- Pretraining uses only BabyLM training data; validation is used for loss checks.
- Chat fine-tuning uses only OASST1 train and validation trees.
- OASST1 test trees are not used for gradient updates, tokenizer training, or model selection.
- The new 30-prompt capacity set and the existing 30-prompt development set are not included in training.
- Conversation trees are split as indivisible groups, preventing sibling responses from crossing splits.
- Every run records the exact model configuration, tokenizer metadata, source manifests, training metrics, generated text, held-out test loss, and byte-normalized assistant-text code length.

## Evaluation

1. Compare assistant-only predictive loss on the untouched OASST1 test split. Use bits per UTF-8 byte for comparisons across different vocabulary sizes; per-token perplexity is not directly comparable across tokenizers. Neither metric is a direct score of answer quality.
2. Compare exact output on the same 30 held-out capacity prompts with chat formatting, temperature 0.8, top-k 40, 80-token cap, and per-prompt deterministic seeds.
3. Keep the original 30 prompts as a second development comparison, not as an unseen test.
4. Manually score the held-out capacity prompts for relevance, completeness, coherence, grammar/readability, and topic consistency, each 0-2. Check factuality separately.
5. Report parameter count, training duration, tokens processed, validation/test loss, and generation quality together.

Do not choose a winner from training loss alone. Do not merge a candidate into the desktop app until its outputs show a real, repeatable improvement.


## Automation

The matrix is implemented in `.github/workflows/capacity-comparison.yml`. It first prepares one shared pinned dataset artifact, then runs the control and three candidates independently so each receives the same data and training budget. Each candidate uploads its tokenizer, pretraining and chat checkpoints, exact generations, metrics, and held-out test report.
