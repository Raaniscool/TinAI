# TinAI

TinAI is an experimental, local English-text learner. Its first milestone is to learn word-to-word patterns from several distinct, human-authored text collections and generate short, imperfect English-like replies on a CPU.

> **Research honesty:** the first version is a genre-balanced word n-gram/Markov language model. It imitates local word patterns. It does not understand meaning, reason, or hold beliefs. It is a baseline to test, not a claim of general intelligence.

## Run TinAI as a normal Windows program

The intended app is **TinAI.exe**, a graphical Windows desktop application. Double-click it to open its own window. You do not need to open PowerShell, install Python, or use a terminal to run the packaged executable.

1. Download the \`TinAI-Windows-Desktop\` artifact from the latest successful run in the [GitHub Actions page](https://github.com/Raaniscool/TinAI/actions).
2. Extract the ZIP file.
3. Double-click \`TinAI.exe\`.
4. Click **Train TinAI**. The first training run downloads the nine selected Project Gutenberg plain-text books, so it needs internet access.
5. When training finishes, chat in the conversation panel. Later launches load the saved model and work offline.

The downloaded text and saved model are stored in \`%LOCALAPPDATA%\\TinAI\\\`, not beside the executable. This lets the app work even when the EXE is in a Downloads folder.

## Build the Windows executable yourself

For developers who want to build from source:

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Double-click \`build_windows.bat\`.
4. The resulting app is \`dist\\TinAI.exe\`.

The build script runs unit tests and packages the GUI with PyInstaller's windowed mode. The finished executable does not show a console window.

## Corpora

The initial training collection is split into four distinct genres:

- **Narrative fiction:** Lewis Carroll, Mary Shelley, Arthur Conan Doyle.
- **Stage dialogue and drama:** William Shakespeare.
- **Argument and civic essays:** Alexander Hamilton, John Jay, James Madison, Thomas Paine.
- **Expository writing:** Hendrik Willem van Loon, Thomas Henry Huxley, William Strunk.

See [CORPORA.md](CORPORA.md) for every title, author, eBook ID, source, and rights note. TinAI downloads the original plain-text book files. It does not train on Project Gutenberg's generated catalog summaries.

The listed editions are described as public domain in the United States. Copyright status can differ elsewhere. TinAI keeps the source URLs and book metadata in its manifest so the data can be audited.

## Source commands

The graphical app is launched with:

\`\`\`powershell
py tinai_gui.py
\`\`\`

The optional terminal trainer and chat interface remain available for debugging:

\`\`\`powershell
py tinai.py --train
py tinai.py --chat
\`\`\`

## Project layout

- \`tinai_gui.py\` — graphical Windows application.
- \`tinai.py\` — generation logic and optional terminal interface.
- \`train.py\` — corpus downloader, text cleaning, and model trainer.
- \`corpora.json\` — auditable corpus manifest.
- \`test_tinai.py\`, \`test_tinai_gui.py\` — automated tests.
- \`build_windows.bat\` — local Windows GUI executable builder.
- \`.github/workflows/build-windows.yml\` — builds and uploads the Windows executable.

## Limitations and next experiments

This prototype has no tokenizer vocabulary learning, neural embeddings, semantic representation, conversation memory, or factuality checking. Its output may be repetitive, historically dated, or grammatically odd. Next steps should measure held-out perplexity, compare genre balance, add a validation split, and test a small neural baseline before claiming language improvement.

## Data and attribution

The original works remain attributable to their human authors. Project Gutenberg provides the downloadable editions and book-level rights notices. See [license information](https://www.gutenberg.org/policy/license.html) and [permission guidance](https://www.gutenberg.org/policy/permission.html).
