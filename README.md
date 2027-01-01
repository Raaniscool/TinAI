# TinAI

TinAI is an experimental, local English-text learner. The first milestone is deliberately modest: learn word-to-word patterns from several distinct, human-authored text collections and generate short, imperfect English-like replies on a CPU.

> **Research honesty:** this first version is a genre-balanced word n-gram/Markov language model. It can imitate local word patterns, but it does not understand meaning, hold beliefs, or reason like a person. This is a baseline to test, not a claim of general intelligence.

## Run it on Windows

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Double-click `build_windows.bat` to build `dist\TinAI.exe`, or run:
   ```powershell
   py tinai.py
   ```
4. On first launch choose **Train**. TinAI downloads the selected Project Gutenberg plain-text books into `data\raw\`, trains the model, and saves it to `models\tinai_model.json`.
5. Choose **Chat** and start typing.

The first training run needs an internet connection. After the books and model are saved, chat works offline.

## Corpora

The initial training collection is deliberately split into genres so one large book or style does not dominate:

- **Narrative fiction:** Lewis Carroll, Mary Shelley, Arthur Conan Doyle.
- **Stage dialogue and drama:** William Shakespeare.
- **Argument and civic essays:** Alexander Hamilton, John Jay, James Madison, Thomas Paine.
- **Expository writing:** Hendrik Willem van Loon, Thomas Henry Huxley, William Strunk.

See [CORPORA.md](CORPORA.md) for every title, author, eBook ID, source, and rights note. TinAI downloads the original plain-text book files; it does not train on Project Gutenberg's generated catalog summaries.

Project Gutenberg labels the listed texts public domain in the United States. Copyright status can differ outside the US. TinAI keeps the source URLs and book metadata in its manifest so the data can be audited.

## Commands

```powershell
py tinai.py            # interactive menu
py tinai.py --train    # download books and train
py tinai.py --chat     # open chat (requires a trained model)
py tinai.py --chat --genre fiction
```

Genres: `all`, `fiction`, `drama`, `civic_essays`, `expository`.

## Project layout

- `tinai.py` — interactive console application and generation.
- `train.py` — download, clean, tokenize, and train the model.
- `corpora.json` — auditable corpus manifest.
- `data/raw/` — downloaded source texts (created at runtime; not committed).
- `models/` — trained model (created at runtime; not committed).
- `.github/workflows/build-windows.yml` — builds a Windows executable on pushes.

## Limitations and next experiments

This prototype has no tokenizer vocabulary learning, neural embeddings, semantic representation, conversation memory, or factuality checking. Its output may be repetitive, historically dated, or grammatically odd. Next steps should measure held-out perplexity, compare genre balance, add a validation split, and test a small neural baseline before claiming language improvement.

## Data and attribution

The original works remain attributable to their human authors. Project Gutenberg provides the downloadable editions and book-level rights notices. See [Project Gutenberg's license information](https://www.gutenberg.org/policy/license.html) and [permission guidance](https://www.gutenberg.org/policy/permission.html).
