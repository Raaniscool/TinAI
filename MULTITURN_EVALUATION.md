# TinAI multi-turn chat evaluation

This is a separate evaluation track for conversational continuity. It must remain held out from training, tokenizer fitting, and prompt tuning.

## What it tests

The 12 dialogue scenarios cover:
- retaining facts supplied earlier in the conversation;
- applying corrections instead of repeating outdated facts;
- resolving references and pronouns;
- following formatting and style preferences across turns;
- carrying constraints through a changing task;
- multi-step arithmetic and reasoning;
- maintaining topic continuity.

The file \`MULTITURN_EVALUATION.json\` contains 12 dialogues and 34 user turns. Each turn has explicit human-review checks. Those checks are evaluation criteria, not answer strings or training targets.

## Run

\`\`\`bash
python -m unittest test_multiturn_evaluation -v
python -m experiments.small_lm.evaluate_dialogues \\
  --dialogues MULTITURN_EVALUATION.json \\
  --checkpoint runs/control/chat/model.pt \\
  --tokenizer artifacts/control/tokenizer.json \\
  --output runs/control/chat/multiturn-evaluation.json
\`\`\`

The evaluator appends each generated assistant response to the conversation before generating the next turn. This tests actual context carryover rather than treating each question as an independent prompt. It uses deterministic per-turn seeds and the same generation settings for every model. Each generated turn also records the encoded prompt length, model context-window size, and number of earliest prompt tokens dropped. This is important because the candidate models have 256- or 512-token windows: a long dialogue can exceed the window, and the model then cannot see the oldest part of that history.

## Evaluate the four capacity candidates from an existing run

After this evaluation workflow has reached the repository's default branch and the `TinAI Capacity Comparison` workflow has completed successfully, run `.github/workflows/capacity-multiturn-evaluation.yml` with that workflow run's numeric ID as `capacity_run_id`. GitHub only enables manual workflow dispatch for workflows present on the default branch. The workflow downloads each candidate's already-trained checkpoint and tokenizer from the selected run, then generates one 12-dialogue / 34-turn report per candidate. It does not retrain any model. Each report is uploaded as `TinAI-MultiTurn-<candidate>` and keeps `human_scores` empty for manual review. The selected run must contain all four `TinAI-Capacity-<candidate>` artifacts; an incomplete run will fail rather than silently skip a candidate.

## Scoring

Review each dialogue as a whole. For each turn, score:
- Context use: 0 = misses prior context; 1 = partial; 2 = correct.
- Relevance: 0 = unrelated; 1 = partly relevant; 2 = directly relevant.
- Instruction and constraint following: 0 = ignores; 1 = partial; 2 = follows.
- Clarity: 0 = incoherent; 1 = understandable but flawed; 2 = clear.

Also record factual errors separately. Do not reward verbosity. Do not infer that a lower training or test loss guarantees better multi-turn behavior.

For fair blind review, replace model names with random labels before rating, shuffle the order of candidate outputs, and use the same rubric for every candidate. Keep the mapping private until ratings are complete.
