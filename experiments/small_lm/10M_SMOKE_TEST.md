# TinAI 10M model smoke-test protocol

The 10M FineWeb-Edu workflow loads the pinned 100M-word prepared corpus and the verified 8,192-entry byte-level BPE tokenizer.

It uses the existing causal Transformer trainer with 10 layers, 8 attention heads, width 256, and context 512. The smoke run is intentionally limited to 2,000 training documents, 500 validation documents, and 20 optimizer updates. It records the exact parameter count, train/validation loss, training throughput, process RSS, operating-system peak RSS, checkpoint reload, and a short generation-path check.

This test checks that the real tokenizer, corpus format, model configuration, optimizer, checkpoint format, and generation code work together. It is not a quality benchmark and does not claim the model is conversationally useful. Full pretraining is a separate, longer phase and should be sized from the measured throughput rather than guessed.
