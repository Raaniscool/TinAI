# TinAI conversational retrieval and generation audit

## Scope

This audit investigates the user-observed outputs:

- `Hello` → `Hello, old sinner!`
- `Bye` → `Good bye, and if i must have fallen on her little girl thought she must make each other's acquaintance.`
- `How are you?`, `Nature is`, `Nature`, and `What do you like to talk about?` → no complete learned sentence.

The source audit used the current `main` code and the exact 78-book corpus manifest. The packaged pretrained model itself is not checked into the repository, so individual model transition counts could not be inspected directly.

## Confirmed cause: two-token transitions splice source sentences

Training aggregates transitions by the preceding two tokens across every sentence in a genre. The retrieval index chooses an opening prefix from a sentence containing a prompt word, but generation then looks up the next word from the shared genre-wide transition table. It does not retain the identity of the source sentence.

This makes it possible for a transition observed in one book to continue an opening selected from another book whenever their last two tokens match.

### Reconstructed `Hello, old sinner!` failure

The corpus manifest places both *The Adventures of Tom Sawyer* (#74) and *A Christmas Carol* (#46) in `everyday_adventure_fiction`.

- Twain's *Tom Sawyer* contains the dialogue opening `Hello, old chap...`.
- Dickens's *A Christmas Carol* contains `...covetous, old sinner!`.

The shared two-token context `, old` can take `sinner` from Dickens even after TinAI has selected the Twain opening. The two source excerpts are verified in the original text / corpus sources; the precise model path is a code-grounded reconstruction because the bundled transition table is not public.

## Reconstructed goodbye contamination

The corpus manifest also places *A Little Princess* (#146) in `everyday_adventure_fiction`. The source contains the sentence:

> As soon as lessons are over you must make each other's acquaintance.

It also contains separate references to a `little girl`. TinAI's shared two-token table can recombine these local phrases with a goodbye opening. The entire user-observed reply is not a source sentence in the audited material; it is consistent with cross-sentence generation.

## Why several prompts produced no reply

The retrieval function removes question words, pronouns, auxiliary verbs, and prepositions before scoring. Consequently, `How are you?` loses every query token before association lookup. For `What do you like to talk about?`, only a small number of content terms remain, and the additional inverse-frequency cutoff can discard common terms. The actual reason a particular run returned no reply cannot be pinned down further without the packaged model's association counts and the selected style setting.

## Fix applied

- Pretrained models now use a three-token context to predict the next token (a four-gram model).
- Association openings include the first three lexical words, so generation starts with enough context.
- Version-3 models do not fall back to the old two-token table when a three-token context is missing. The generator stops and tries another retrieved opening instead of silently switching to a much less specific transition.
- The model format is versioned so an old local model is not mistaken for the new one. The desktop build workflow will regenerate and bundle the matching pretrained model.

This is a targeted reduction in phrase splicing, not a guarantee of semantic relevance. Repeated three-token contexts can still have multiple continuations, and the Markov model still has no semantic representation or conversation memory.

## Regression coverage

A synthetic test recreates the exact structural failure: `Hello, old chap.` and `covetous, old sinner!` share the two-token context `, old`. The four-gram generator must preserve `Hello, old chap.` instead of selecting `sinner` from the unrelated sentence. A training test checks that three-token transition contexts are actually recorded.

## Remaining work

A final quality evaluation must be run using the newly built executable and the exact existing evaluation prompt set. The model binary is not available in the repository, so this audit does not claim that the new pretrained model has already passed real-prompt evaluation. The next corpus-focused improvement should expand natural conversational examples, while keeping retrieval and source provenance measurable.
