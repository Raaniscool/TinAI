# Resumable 10M pretraining

The CPU pretraining command accepts an optional `--init-checkpoint` argument. A saved checkpoint includes model weights, AdamW optimizer state, cumulative optimizer steps and valid target tokens, tokenizer SHA-256, and training/validation file hashes.

When resuming, TinAI loads the model and optimizer states, checks that vocabulary size and context length match, and rejects a different tokenizer or changed train/validation files when those hashes are available. The next stage uses a seed offset by the number of completed optimizer steps to avoid restarting the same initial shuffle/RNG sequence.

This is optimizer-state continuation, not exact mid-epoch replay: each process rebuilds its data loader and starts a new seeded permutation. A segment is saved at the end of the run, so choose segment sizes that complete within the runner limit and preserve each resulting checkpoint artifact before starting the next segment.

Regression coverage exercises a short fresh run, restores the optimizer for a second segment, checks cumulative step/token metadata, and confirms a tokenizer mismatch is refused.
