# 10M FineWeb-Edu pretraining stage 1

This marker starts the first real-corpus pretraining segment after the model, tokenizer, full-corpus audit, and resume regression checks are in place.

Configuration:
- Parameters: 10,126,336 (vocabulary 8,192; context 512; 10 layers; 8 heads; width 256)
- Training split only: 113,820 documents and 142,533,318 BPE tokens before BOS/EOS document markers
- Batch size 2, context 512, 15,000 optimizer steps
- Maximum token positions processed in this segment: 15,360,000, with actual supervised targets slightly lower due to padding
- Validation split is used only for periodic loss checks; the test split remains untouched
- Saves model weights and AdamW state in the checkpoint so a later segment can continue training

This is a partial pretraining segment, not a complete epoch and not a claim of conversational quality. The uploaded artifact contains raw 30-prompt generations for later inspection and human review.
