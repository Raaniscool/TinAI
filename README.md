# TinAI

TinAI is an experimental, local English-text learner. The current milestone is to learn word-to-word patterns from diverse, human-authored English texts and generate short, imperfect replies on a CPU.

> **Research honesty:** the current model is a genre-balanced word trigram / Markov language model. It imitates local word patterns. It does not understand meaning, reason, or hold beliefs. It is a baseline to measure before trying a more capable architecture.

## Run TinAI as a normal Windows program

TinAI.exe is a graphical desktop application. Double-click it to open its own window. You do not need PowerShell, Python, or a terminal to use the packaged executable.

1. Open the [GitHub Actions page](https://github.com/Raaniscool/TinAI/actions) and select the latest successful **Build TinAI Windows Desktop App** run.
2. Download the **TinAI-Windows-Desktop** artifact and extract the ZIP.
3. Double-click TinAI.exe.
4. Click **Train TinAI**. The first run downloads the 70 selected plain-text books, so it needs internet access. It reuses any source files already saved locally.
5. When training finishes, chat in the conversation panel. Later launches load the saved model and work offline. If you already trained an earlier TinAI build, press Train TinAI once in this updated version to replace the older model with the expanded 21-corpus model.

The source texts and trained model are stored in %LOCALAPPDATA%\\TinAI\\, not beside the executable. This lets the app work even when the EXE is in your Downloads folder.

## Desktop app sections

The TinAI desktop window is organized into five tabs:

- **Chat:** conversation window, corpus/style selector, reply-size selector, clear and export controls.
- **Training:** full-library training button, file-by-file progress, and a live training log. You can also browse for multiple local `.txt` documents in File Explorer. Selected files are remembered between launches and added as a separate **My TXT documents** corpus; each file contributes up to 8,000 words.
- **Corpora:** browse all 21 categories and inspect every source book and author/translator.
- **Settings:** Dark/Light theme, default corpus, reply length, local chat-history saving, and training confirmation.
- **Model:** trained book/word/context statistics, source-library version status, and model storage location.

Settings are saved locally in %LOCALAPPDATA%\\TinAI\\settings.json. Chat history is optional and remains on the computer when enabled. Selected TXT file paths are stored in %LOCALAPPDATA%\\TinAI\\custom_txt_sources.json; the original files are read in place and are not copied or modified.

## The training library

TinAI now has **21 separate corpora containing 70 unique books**. They cover narrative fiction, drama, civic essays, general exposition, memoirs, diaries, letters, travel writing, philosophy, poetry, folklore, nature writing, astronomy, social observation, economics, cooking, English grammar, biology, history, humorous conversation, and everyday/adventure fiction.

Each book is capped at 8,000 training words, giving a maximum of 560,000 built-in training words (the actual total depends on usable source text). Each corpus gets its own transition table. When TinAI is set to All styles, it selects one corpus for an entire reply instead of mixing styles word by word. This keeps a large book from dominating the model and makes the corpora independently selectable.

See CORPORA.md for every title, human author or translator, eBook ID, source page, and data-handling notes.

## Human authorship and rights

TinAI downloads only the original plain-text book files from Project Gutenberg. It does not train on catalog pages or their automatically generated descriptions. Some sources are English translations or human-edited collections of older works; the English translation or adaptation is human-authored. The source inventory identifies translators and editors where relevant.

The selected Project Gutenberg editions are labelled public domain in the United States on their catalogue records. Copyright rules can differ in other countries. See Project Gutenberg's [license information](https://www.gutenberg.org/policy/license.html) and [permission guidance](https://www.gutenberg.org/policy/permission.html).

Older texts can contain outdated scientific claims, social assumptions, or dated vocabulary. The model can repeat those patterns, so its output should not be treated as a reliable source of facts.

## Build the Windows executable yourself

For developers who want to build from source:

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Double-click build_windows.bat.
4. The resulting app is dist\\TinAI.exe.

The build script runs unit tests and packages the GUI with PyInstaller's windowed mode. The finished executable does not show a console window.

## Source commands

The graphical app can also be started from source with:

```powershell
py tinai_gui.py
```

The optional terminal trainer and chat interface remain available for debugging:

```powershell
py tinai.py --train
py tinai.py --chat
```

## Project layout

- tinai_gui.py — graphical Windows application.
- tinai.py — generation logic and optional terminal interface.
- train.py — corpus downloader, text cleaning, and model trainer.
- corpora.json — auditable source manifest.
- test_tinai.py and test_tinai_gui.py — automated tests.
- build_windows.bat — local Windows GUI executable builder.
- .github/workflows/build-windows.yml — builds and uploads the Windows executable.

## Limitations and next experiments

This prototype has no learned subword tokenizer, neural embeddings, semantic representation, conversation memory, or factuality checking. Its output may be repetitive, historically dated, or grammatically odd. Next steps should create held-out validation text, measure perplexity, compare corpus effects, and test a small neural baseline before claiming language improvement.


## HTTPS certificate errors

TinAI verifies HTTPS certificates when downloading Project Gutenberg books and uses
the operating system's trusted certificate store. If Windows reports that the
certificate chain is untrusted, check whether a network filter, proxy, or security
program is inspecting encrypted traffic and whether its root certificate is properly
trusted by Windows. You can also try another trusted network. TinAI does not disable
certificate verification to work around this error.
