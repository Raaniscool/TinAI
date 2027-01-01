"""Download human-authored Project Gutenberg books and train TinAI's word n-gram model.

Only the original plain-text ebook files are used. Catalog pages and catalog summaries
are never downloaded as training data.
"""
from __future__ import annotations

import hashlib
import json
import re
import ssl
import time
import urllib.error
import urllib.request

import truststore
from collections import Counter
from pathlib import Path
from typing import Any, Sequence
import codecs

START = "<START>"
SEPARATOR = "\u241f"
PUNCTUATION = {".", "!", "?", ",", ";", ":"}
USER_AGENT = "TinAI/0.1 (local educational language-model experiment)"
BOOK_LIMIT = 8_000

# Use the operating system trust store (Windows CryptoAPI on Windows) while
# retaining normal certificate-chain and hostname verification.
_SSL_CONTEXT = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
_SSL_CONTEXT.verify_mode = ssl.CERT_REQUIRED
_SSL_CONTEXT.check_hostname = True


def is_certificate_verification_error(exc: BaseException) -> bool:
    """Return True for certificate-verification failures, including URLError wrappers."""
    candidates = [exc, getattr(exc, "reason", None), exc.__cause__, exc.__context__]
    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, ssl.SSLCertVerificationError):
            return True
        message = str(candidate).upper()
        if "CERTIFICATE_VERIFY_FAILED" in message or "CERTIFICATE VERIFY FAILED" in message:
            return True
    return False

def load_manifest(root: Path) -> dict[str, Any]:
    path = root / "corpora.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def manifest_fingerprint(manifest: dict[str, Any]) -> str:
    """Return a stable hash for the exact built-in corpus manifest."""
    canonical = json.dumps(
        manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def download_book(book: dict[str, Any], raw_dir: Path) -> Path:
    book_id = int(book["id"])
    destination = raw_dir / f"{book_id}.txt"
    if destination.exists() and destination.stat().st_size > 1000:
        return destination

    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt.utf8",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    errors: list[str] = []
    for url in urls:
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "text/plain,*/*"},
            )
            with urllib.request.urlopen(request, timeout=45, context=_SSL_CONTEXT) as response:
                payload = response.read()
            text = payload.decode("utf-8-sig", errors="replace")
            if len(text) < 1000 or "<html" in text[:500].lower():
                raise ValueError("response was not a usable plain-text ebook")
            destination.write_text(text, encoding="utf-8")
            print(f"  downloaded #{book_id}: {book['title']} ({len(text):,} characters)")
            time.sleep(0.2)
            return destination
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            if is_certificate_verification_error(exc):
                raise RuntimeError(
                    "TinAI could not establish a trusted HTTPS connection to Project Gutenberg. "
                    "Certificate verification is still enabled. Windows does not trust the "
                    "certificate chain presented by this connection. This can happen when a "
                    "network filter, proxy, or security program inspects encrypted traffic and "
                    "its trusted root certificate is missing or misconfigured. Try a different "
                    "trusted network, or ask the device/network administrator to check the "
                    "Windows trusted root certificates. TinAI will not bypass certificate checks.\n"
                    f"Connection details: {exc}"
                ) from exc
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        f"Could not download Project Gutenberg ebook #{book_id} ({book['title']}).\n"
        + "\n".join(errors)
    )

def strip_gutenberg_boilerplate(text: str) -> str:
    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if start:
        text = text[start.end():]
    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if end:
        text = text[:end.start()]
    return text

def tokenize(text: str) -> list[str]:
    # Keep words and sentence punctuation; discard headers' decorative symbols.
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?;,:]", text.lower())


def clean_training_text(text: str, title: str | None = None, author: str | None = None) -> str:
    """Remove Gutenberg wrappers and obvious title-page/catalog material conservatively."""
    text = strip_gutenberg_boilerplate(text).replace("\r\n", "\n").replace("\r", "\n")
    title_key = re.sub(r"[^a-z0-9]+", " ", (title or "").casefold()).strip()
    author_key = re.sub(r"[^a-z0-9]+", " ", (author or "").casefold()).strip()
    metadata_line = re.compile(
        r"^(?:release date|posting date|language|produced by|transcribed by|"
        r"proofread by|ebook|project gutenberg|copyright|publisher|"
        r"illustrations? by|scanned by|prepared by)\b",
        re.IGNORECASE,
    )
    structural_heading = re.compile(
        r"^(?:(?:chapter|chap\.?|book|part|section|act|scene)\s+"
        r"(?:[ivxlcdm]+|[0-9]+|one|two|three|four|five)\b.*|"
        r"(?:contents|table of contents|list of illustrations|illustrations|index|"
        r"preface|foreword|introduction|dedication|epigraph))$",
        re.IGNORECASE,
    )

    output: list[str] = []
    in_contents = False
    contents_skipped_lines = 0
    for line_number, raw_line in enumerate(text.split("\n")):
        line = raw_line.strip()
        if not line:
            if in_contents and contents_skipped_lines >= 2:
                in_contents = False
            elif not in_contents:
                output.append("")
            continue

        normalized = re.sub(r"[^a-z0-9]+", " ", line.casefold()).strip()
        word_count = len(normalized.split())
        if not normalized or re.fullmatch(r"[0-9]+", normalized):
            continue

        if re.fullmatch(r"(?:contents|table of contents|list of illustrations)", normalized):
            in_contents = True
            contents_skipped_lines = 0
            continue
        if in_contents:
            contents_skipped_lines += 1
            # A long punctuated paragraph is stronger evidence of prose than a TOC entry.
            if word_count > 18 and re.search(r"[.!?]", line):
                in_contents = False
            else:
                continue

        if structural_heading.fullmatch(normalized):
            continue
        if line_number < 100 and (
            metadata_line.match(line)
            or (author_key and (normalized == author_key or normalized == f"by {author_key}"))
            or (
                title_key
                and (
                    normalized == title_key
                    or (author_key and title_key in normalized and author_key in normalized and word_count <= 12)
                )
            )
            or (re.match(r"^by\s+", line, re.IGNORECASE) and word_count <= 12)
        ):
            continue
        if line.startswith("***") or re.fullmatch(r"[\s*_=.-]{3,}", line):
            continue
        output.append(line)

    # Gutenberg wraps prose to fixed-width lines. Join single newlines while preserving
    # paragraph boundaries, which keeps sentence splitting from creating false contexts.
    cleaned = "\n".join(output)
    cleaned = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned)
    return cleaned.strip()


def sentence_parts(
    text: str, title: str | None = None, author: str | None = None
) -> list[tuple[str, list[str]]]:
    """Return cleaned, source-preserving sentence text and its normalized tokens."""
    cleaned = clean_training_text(text, title, author)
    parts: list[tuple[str, list[str]]] = []
    for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", cleaned):
        sentence = " ".join(raw_sentence.split()).strip()
        words = tokenize(sentence)
        if words:
            parts.append((sentence, words))
    return parts


def sentence_sequences(
    text: str, title: str | None = None, author: str | None = None
) -> list[list[str]]:
    return [[START, START, START, *words] for _, words in sentence_parts(text, title, author)]


def add_book_counts(
    transitions: dict[str, Counter[str]],
    text: str,
    word_limit: int,
    associations: dict[str, Counter[str]] | None = None,
    title: str | None = None,
    author: str | None = None,
    transitions_4gram: dict[str, Counter[str]] | None = None,
    sentence_index: list[str] | None = None,
    sentence_document_frequency: Counter[str] | None = None,
) -> tuple[int, int]:
    seen_words = 0
    seen_sentences = 0
    for raw_sentence, sentence_words in sentence_parts(text, title, author):
        sequence = [START, START, START, *sentence_words]
        remaining = word_limit - seen_words
        if remaining <= 0:
            break

        # Count lexical words, not punctuation, toward the per-book cap.
        kept_tokens = 0
        kept_words = 0
        for token in sequence[3:]:
            if token not in PUNCTUATION and kept_words >= remaining:
                break
            kept_tokens += 1
            if token not in PUNCTUATION:
                kept_words += 1

        sequence = sequence[: 3 + kept_tokens]
        if kept_words == 0:
            continue
        tokens = sequence[3:]
        full_sentence_was_kept = kept_tokens == len(sentence_words)

        if transitions_4gram is None:
            # Legacy helper path used by compatibility tests.
            for index in range(3, len(sequence)):
                context = sequence[index - 2] + SEPARATOR + sequence[index - 1]
                transitions.setdefault(context, Counter())[sequence[index]] += 1
        else:
            # Strict three-token context: predict the fourth token.
            for index in range(3, len(sequence)):
                context = SEPARATOR.join(sequence[index - 3:index])
                transitions_4gram.setdefault(context, Counter())[sequence[index]] += 1

        # Retain only complete, punctuated sentences for extractive retrieval.
        # A word-limit cutoff must never turn a partial fragment into a reply.
        if (
            sentence_index is not None
            and full_sentence_was_kept
            and tokens
            and tokens[-1] in (".", "!", "?")
        ):
            sentence_index.append(raw_sentence)
            if sentence_document_frequency is not None:
                sentence_document_frequency.update({
                    token for token in tokens if token not in PUNCTUATION
                })

        # Legacy co-occurrence index retained for the Markov baseline experiment.
        if associations is not None:
            lexical_positions = [
                index for index, token in enumerate(tokens)
                if token not in PUNCTUATION and token != START
            ]
            required_words = 3 if transitions_4gram is not None else 2
            if len(lexical_positions) >= required_words:
                prefix = tokens[: lexical_positions[required_words - 1] + 1]
                prefix_key = SEPARATOR.join(prefix)
                for term in set(tokens):
                    if term not in PUNCTUATION and term != START:
                        associations.setdefault(term, Counter())[prefix_key] += 1

        seen_words += kept_words
        seen_sentences += 1
    return seen_words, seen_sentences

def read_local_txt(path: Path) -> str:
    """Read common Windows and Unicode text-file encodings without losing text."""
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read TXT file '{path}': {exc}") from exc

    if payload.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return payload.decode("utf-16")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Windows Notepad's legacy ANSI save format is usually Windows-1252.
        return payload.decode("cp1252")


def build_custom_text_corpus(
    paths: Sequence[str | Path] | None,
    word_limit: int = BOOK_LIMIT,
) -> dict[str, Any] | None:
    """Build a separate corpus from selected local .txt files."""
    if not paths:
        return None

    normalized: list[Path] = []
    seen: set[str] = set()
    for item in paths:
        path = Path(item).expanduser()
        if path.suffix.lower() != ".txt":
            raise RuntimeError(f"Only .txt files can be trained: {path}")
        try:
            path = path.resolve(strict=True)
        except OSError as exc:
            raise RuntimeError(f"TXT source file no longer exists: {path}") from exc
        if not path.is_file():
            raise RuntimeError(f"TXT source is not a file: {path}")
        identity = str(path).casefold()
        if identity not in seen:
            normalized.append(path)
            seen.add(identity)

    if not normalized:
        return None

    transitions: dict[str, Counter[str]] = {}
    transitions_4gram: dict[str, Counter[str]] = {}
    associations: dict[str, Counter[str]] = {}
    sentence_index: list[str] = []
    sentence_document_frequency: Counter[str] = Counter()
    total_words = 0
    total_sentences = 0
    source_files: list[str] = []
    print("[custom_texts] Your local TXT documents")
    for path in normalized:
        text = read_local_txt(path)
        words, sentences = add_book_counts(
            transitions, text, word_limit, associations,
            transitions_4gram=transitions_4gram,
            sentence_index=sentence_index,
            sentence_document_frequency=sentence_document_frequency,
        )
        if words == 0:
            raise RuntimeError(
                f"TXT file '{path.name}' contains no usable English word tokens."
            )
        total_words += words
        total_sentences += sentences
        source_files.append(path.name)
        print(f"  learned {words:,} words from {path.name} ({sentences:,} sentences)")

    compact_4gram = {
        context: [[word, count] for word, count in counts.most_common()]
        for context, counts in transitions_4gram.items()
    }
    print(
        f"  local TXT total: {total_words:,} words from "
        f"{len(source_files)} files; {len(compact_4gram):,} contexts\n"
    )
    return {
        "description": "Text learned from TXT documents selected by the user.",
        "book_count": len(source_files),
        "training_words": total_words,
        "source_files": source_files,
        "context_count": len(compact_4gram),
        "association_count": len(associations),
        "sentence_count": total_sentences,
        "sentence_index": sentence_index,
        "sentence_document_frequency": dict(sentence_document_frequency),
        "associations": {
            term: [[prefix, count] for prefix, count in options.most_common()]
            for term, options in associations.items()
        },
        "transitions_4gram": compact_4gram,
    }

def train_model(
    root: Path,
    word_limit: int = BOOK_LIMIT,
    data_root: Path | None = None,
    extra_text_paths: Sequence[str | Path] | None = None,
    pretrained: bool = False,
) -> Path:
    manifest = load_manifest(root)
    custom_corpus = build_custom_text_corpus(extra_text_paths, word_limit)
    output_root = data_root or root
    raw_dir = output_root / "data" / "raw"
    model_dir = output_root / "models"
    raw_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    model: dict[str, Any] = {
        "format_version": 4,
        "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
        "context_separator": SEPARATOR,
        "corpora": {},
    }
    total_words = 0
    total_books = 0

    print("\nTIN AI | HUMAN-WRITTEN CORPUS TRAINING")
    print("Source: Project Gutenberg plain-text editions")
    print("Each book is capped to keep genre contributions more balanced.\n")

    for genre, details in manifest.items():
        transitions: dict[str, Counter[str]] = {}
        transitions_4gram: dict[str, Counter[str]] = {}
        associations: dict[str, Counter[str]] = {}
        sentence_index: list[str] = []
        sentence_document_frequency: Counter[str] = Counter()
        genre_words = 0
        genre_sentences = 0
        genre_books = 0
        print(f"[{genre}] {details['description']}")
        for book in details["books"]:
            source_path = download_book(book, raw_dir)
            raw_text = source_path.read_text(encoding="utf-8", errors="replace")
            words, sentences = add_book_counts(
                transitions, raw_text, word_limit, associations,
                title=book.get("title"), author=book.get("author"),
                transitions_4gram=transitions_4gram,
                sentence_index=sentence_index,
                sentence_document_frequency=sentence_document_frequency,
            )
            if words == 0:
                raise RuntimeError(
                    f"No usable text extracted from ebook #{book['id']} ({book['title']})."
                )
            genre_words += words
            genre_sentences += sentences
            genre_books += 1
            print(f"  learned {words:,} words from {book['title']} ({sentences:,} sentences)")

        compact_4gram = {
            context: [[word, count] for word, count in counts.most_common()]
            for context, counts in transitions_4gram.items()
        }
        model["corpora"][genre] = {
            "description": details["description"],
            "book_count": genre_books,
            "training_words": genre_words,
            "context_count": len(compact_4gram),
            "association_count": len(associations),
            "sentence_count": genre_sentences,
            "sentence_index": sentence_index,
            "sentence_document_frequency": dict(sentence_document_frequency),
            "associations": {
                term: [[prefix, count] for prefix, count in options.most_common()]
                for term, options in associations.items()
            },
            "transitions_4gram": compact_4gram,
        }
        total_words += genre_words
        total_books += genre_books
        print(f"  genre total: {genre_words:,} words; {len(compact_4gram):,} contexts\n")

    custom_file_count = 0
    custom_word_count = 0
    if custom_corpus:
        model["corpora"]["custom_texts"] = custom_corpus
        custom_file_count = int(custom_corpus["book_count"])
        custom_word_count = int(custom_corpus["training_words"])
        total_books += custom_file_count
        total_words += custom_word_count

    model["summary"] = {
        "books": total_books,
        "gutenberg_books": total_books - custom_file_count,
        "custom_text_files": custom_corpus.get("source_files", []) if custom_corpus else [],
        "custom_text_training_words": custom_word_count,
        "training_words": total_words,
        "retrieval_sentences": sum(len(part.get("sentence_index", [])) for part in model["corpora"].values()),
        "genres": len(model["corpora"]),
        "book_ids": sorted(
            int(book["id"])
            for details in manifest.values()
            for book in details["books"]
        ),
        "library_fingerprint": manifest_fingerprint(manifest),
        "pretrained": bool(pretrained),
        "source": ("Project Gutenberg original plain-text ebooks + user-selected local TXT files" if custom_corpus else "Project Gutenberg original plain-text ebooks"),
    }

    output_path = model_dir / "tinai_model.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"TRAINING COMPLETE: {total_words:,} words from {total_books} sources.")
    print(f"Model saved to: {output_path}")
    return output_path

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train TinAI from its built-in corpus library.")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="mark this model as the ready-to-use model bundled with the desktop app",
    )
    arguments = parser.parse_args()
    train_model(Path(__file__).resolve().parent, pretrained=arguments.pretrained)
