# TinAI

TinAI is an experimental, local English-text learner. Its default chat system indexes complete sentences from human-authored English texts, compares a user's message with those sentences using word-frequency weights and phrase overlap, and returns one complete learned sentence. The earlier four-gram Markov generator remains available as a separate baseline experiment, but it is no longer used for normal chat.

> **Research honesty:** the sentence retriever is an extractive language system, not a semantic or reasoning model. It can return a grammatical English sentence when the training library contains a strong textual match, but it does not understand the question, reliably recognize synonyms, plan an answer, or create new wording. A sentence can share words with a prompt while still being the wrong answer. TinAI must be evaluated for relevance and factual correctness separately from grammar. The project’s first-month target is a small local English-producing prototype, not a human-level assistant; see [FIRST_MONTH_ROADMAP.md](FIRST_MONTH_ROADMAP.md).

## Run TinAI as a normal Windows program

TinAI.exe is a graphical desktop application. Double-click it to open its own window. You do not need PowerShell, Python, or a terminal to use the packaged executable.

1. Open the [GitHub Actions page](https://github.com/Raaniscool/TinAI/actions) and select the latest successful **Build TinAI Windows Desktop App** run.
2. Download the **TinAI-Windows-Desktop** artifact and extract the ZIP.
3. Double-click TinAI.exe. The app includes a pretrained model built from the current 78-book, 21-corpus library, so it is ready to chat on first launch.
4. Chat immediately. The first launch copies the bundled model into %LOCALAPPDATA%\\TinAI\\models\\tinai_model.json; later launches load that local copy and work offline.
5. Use **Start training** only when you want to rebuild from the bundled library or include your additional TXT documents. Retraining downloads any missing source books and therefore needs internet access. When the app is updated with a newer library, it automatically replaces an outdated built-in model with the matching bundled pretrained model.
6. To update TinAI later, open **Settings** and press **Check for updates**. TinAI checks the latest stable GitHub release, downloads the desktop program and installer helper, verifies both SHA-256 hashes, asks before installing, then closes and reopens itself. Your local model, settings, chat history, and TXT source list remain in `%LOCALAPPDATA%\\TinAI\\`.

The writable model and settings are stored in %LOCALAPPDATA%\\TinAI\\, not beside the executable. The bundled pretrained model is read-only inside the app and copied into this folder on first launch.

## Desktop app sections

The TinAI desktop window is organized into five tabs:

- **Chat:** conversation window, corpus/style selector, reply-size selector, clear and export controls.
- **Training:** full-library training button, file-by-file progress, and a live training log. You can also browse for multiple local `.txt` documents in File Explorer. Selected files are remembered between launches and added as a separate **My TXT documents** corpus; each file contributes up to 8,000 words.
- **Corpora:** browse all 21 categories and inspect every source book and author/translator.
- **Settings:** Dark/Light theme, default corpus, reply length, local chat-history saving, and training confirmation.
- **Model:** trained book/word/context statistics, source-library version status, and model storage location.

Settings are saved locally in %LOCALAPPDATA%\\TinAI\\settings.json. Chat history is optional and remains on the computer when enabled. Selected TXT file paths are stored in %LOCALAPPDATA%\\TinAI\\custom_txt_sources.json; the original files are read in place and are not copied or modified.

## The training library

TinAI now has **21 separate corpora containing 78 unique books**. They cover narrative fiction, drama, civic essays, general exposition and educational dialogue, everyday geography and community life, histories of technology, memoirs, diaries, letters, travel writing, philosophy, poetry, folklore, nature writing and science lectures, astronomy lessons and tutor-student dialogue, social observation, economics, cooking, English grammar, biology, history, humorous conversation, and everyday/adventure fiction.

Each book is capped at 8,000 training words, giving a maximum of 624,000 built-in training words (the actual total depends on usable source text). Each corpus stores its own complete-sentence index, sentence-level document frequencies, four-gram transition table, and legacy association index. Normal chat ranks complete sentences using weighted coverage of distinctive prompt words plus adjacent phrase overlap. Short prompts made only of common words use the full phrase and need stronger coverage. TinAI returns the original stored sentence unchanged; it does not continue the sentence with Markov transitions or splice words from another source sentence. A sentence must fit fully within the per-book word limit and end with observed sentence punctuation before it can enter the retrieval index. The four-gram generator is retained for side-by-side research, not as the default reply path. Exact word overlap remains a major limitation: retrieval cannot infer that two different words are synonyms or prove that a sentence answers a question.

See CORPORA.md for every title, human author or translator, eBook ID, source page, and data-handling notes. See [EVALUATION_PROMPTS.md](EVALUATION_PROMPTS.md) for a fixed 30-prompt set to compare model outputs across versions. Run `python evaluate_tinai.py` after training to save the exact full-corpus outputs in `evaluation-results.json`; CI also uploads this report separately. The report counts successful retrievals but deliberately does not assign an automatic relevance or factuality score.

## Human authorship and rights

TinAI downloads only the original plain-text book files from Project Gutenberg. It does not train on catalog pages or their automatically generated descriptions. Some sources are English translations or human-edited collections of older works; the English translation or adaptation is human-authored. The source inventory identifies translators and editors where relevant.

The selected Project Gutenberg editions are labelled public domain in the United States on their catalogue records. Copyright rules can differ in other countries. See Project Gutenberg's [license information](https://www.gutenberg.org/policy/license.html) and [permission guidance](https://www.gutenberg.org/policy/permission.html).

Older texts can contain outdated scientific claims, social assumptions, or dated vocabulary. The model can repeat those patterns, so its output should not be treated as a reliable source of facts.

## Build the Windows executable yourself

For developers who want to build from source:

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Double-click build_windows.bat. The script downloads the source books (or reuses cached downloads), trains the bundled model, runs the tests, and builds the executable.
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
- train.py — corpus downloader, front-matter cleaning, sentence-index and Markov-baseline builders, and model trainer.
- corpora.json — auditable source manifest.
- test_tinai.py and test_tinai_gui.py — automated tests.
- build_windows.bat — local Windows GUI executable builder.
- update_manager.py — checks GitHub releases and verifies downloaded update files.
- tinai_updater.py — safely replaces the running Windows executable after TinAI exits.
- .github/workflows/build-windows.yml — builds the Windows app and updater, uploads the artifact, and publishes versioned releases for in-app updates.

## Limitations and next experiments

The current chat system has no learned subword tokenizer, neural embeddings, semantic representation, conversation memory, or factuality checking. Exact word overlap means it will miss synonyms and can select a sentence that mentions the right topic without answering the question. It cannot produce a novel explanation: its reply must already exist as a complete sentence in the training library. The retained four-gram baseline has the additional weakness that it generates text from learned token transitions. The next research steps are stronger phrase/subword representations, a held-out evaluation set, and a small locally trainable language-generation experiment. A future generator should replace retrieval only after it demonstrates better grammar and relevance on prompts it was not trained on.


## HTTPS certificate errors

TinAI verifies HTTPS certificates when downloading Project Gutenberg books and uses
the operating system's trusted certificate store. If Windows reports that the
certificate chain is untrusted, check whether a network filter, proxy, or security
program is inspecting encrypted traffic and whether its root certificate is properly
trusted by Windows. You can also try another trusted network. TinAI does not disable
certificate verification to work around this error.
