"""TinAI sentence-retrieval chat and retained word-Markov baseline."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from train import START, SEPARATOR, tokenize, train_model

def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent

ROOT = app_root()
MODEL_PATH = ROOT / "models" / "tinai_model.json"
GENRES = ("all", "fiction", "drama", "civic_essays", "expository", "memoirs_and_life_writing", "diaries_and_journals", "letters_and_correspondence", "travel_and_exploration", "philosophy_and_ethics", "poetry", "folklore_and_fables", "nature_and_field_observation", "astronomy_and_space_science", "social_observation", "economics_and_commerce", "cooking_and_food_writing", "english_grammar_and_style", "biology_and_evolution", "historical_narrative", "custom_texts")

RETRIEVAL_STOPWORDS = frozenset("""
a an the and or but if then else when while where what which who whom whose why how
am is are was were be been being do does did done have has had having
i me my mine myself we us our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs themselves
for from of on in into onto to at by with without about above below between through
during before after over under around as because since so than that this these those
there here can could may might must shall should will would please
""".split())


def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "TinAI has not been trained yet. Choose Train from the menu first."
        )
    with MODEL_PATH.open("r", encoding="utf-8") as handle:
        model = json.load(handle)
    corpora = model.get("corpora")
    if (
        model.get("format_version") != 4
        or model.get("model_type") != "sentence_retrieval_with_fourgram_markov_baseline"
        or not isinstance(corpora, dict)
        or not corpora
        or any(
            not isinstance(part, dict)
            or not isinstance(part.get("sentence_index"), list)
            or not isinstance(part.get("sentence_document_frequency"), dict)
            for part in corpora.values()
        )
    ):
        raise ValueError("This TinAI build needs a newly trained association model. Open Training and train again.")
    return model

def weighted_token(options: list[list[Any]]) -> str | None:
    """Choose the most frequently observed continuation, breaking ties consistently."""
    valid = [
        (str(item[0]), max(0, int(item[1])))
        for item in options
        if isinstance(item, (list, tuple)) and len(item) >= 2
    ]
    if not valid:
        return None
    token, count = max(valid, key=lambda item: item[1])
    return token if count > 0 else None

def next_word(
    corpora: dict[str, Any],
    genre: str,
    context: tuple[str, ...],
) -> str | None:
    """Predict from an exact three-token context; do not back off in v3 models."""
    if len(context) < 2:
        return None
    key_4gram = SEPARATOR.join(context[-3:])
    key_legacy = SEPARATOR.join(context[-2:])

    def options_for(data: dict[str, Any]) -> list[list[Any]] | None:
        fourgram = data.get("transitions_4gram")
        if isinstance(fourgram, dict):
            # Strict long-context lookup. Missing context means stop, not splice.
            return fourgram.get(key_4gram)
        # Compatibility for small legacy test models only.
        transitions = data.get("transitions", {})
        return transitions.get(key_legacy) if isinstance(transitions, dict) else None

    if genre == "all":
        available = [
            options
            for data in corpora.values()
            if (options := options_for(data))
        ]
        if not available:
            return None
        return weighted_token(random.choice(available))

    options = options_for(corpora[genre])
    return weighted_token(options) if options else None


def format_tokens(tokens: list[str]) -> str:
    output = ""
    capitalize_next = True
    for token in tokens:
        if token in (".", "!", "?", ",", ";", ":"):
            output = output.rstrip() + token + " "
            if token in (".", "!", "?"):
                capitalize_next = True
        else:
            word = token.capitalize() if capitalize_next else token
            output += word + " "
            capitalize_next = False
    return output.strip()


def rank_association_starts(
    corpus_data: dict[str, Any],
    prompt_tokens: list[str],
) -> list[tuple[float, str]]:
    """Rank learned sentence openings against prompt words.

    Normal prompts ignore common function words. When every prompt word is a
    function word (for example, "How are you?"), retain the rarest learned
    prompt terms instead of discarding the entire message.
    """
    associations = corpus_data.get("associations", {})
    sentence_count = max(1, int(corpus_data.get("sentence_count", 1)))
    terms = sorted(set(prompt_tokens))
    informative_terms = [term for term in terms if term not in RETRIEVAL_STOPWORDS]
    fallback_mode = not informative_terms

    if fallback_mode:
        available_terms = [term for term in terms if associations.get(term)]
        if not available_terms:
            return []

        term_idf: dict[str, float] = {}
        for term in available_terms:
            document_frequency = sum(
                max(0, int(item[1]))
                for item in associations[term]
                if isinstance(item, (list, tuple)) and len(item) >= 2
            )
            term_idf[term] = math.log(
                (sentence_count + 1) / (document_frequency + 1)
            )

        best_idf = max(term_idf.values())
        if best_idf > 0:
            selected_terms = [
                term for term, score in term_idf.items()
                if score >= best_idf * 0.85
            ]
        else:
            least_common = min(
                sum(max(0, int(item[1])) for item in associations[term])
                for term in available_terms
            )
            selected_terms = [
                term for term in available_terms
                if sum(max(0, int(item[1])) for item in associations[term]) == least_common
            ]
    else:
        selected_terms = informative_terms

    scores: dict[str, float] = {}
    for term in selected_terms:
        options = associations.get(term)
        if not options:
            continue
        document_frequency = sum(
            max(0, int(item[1]))
            for item in options
            if isinstance(item, (list, tuple)) and len(item) >= 2
        )
        if document_frequency <= 0:
            continue
        inverse_frequency = math.log(
            (sentence_count + 1) / (document_frequency + 1)
        )
        if fallback_mode:
            inverse_frequency = max(0.15, inverse_frequency)
        elif inverse_frequency < 0.6:
            continue

        for prefix, count in options:
            frequency = max(0, int(count))
            if frequency:
                scores[str(prefix)] = scores.get(str(prefix), 0.0) + (
                    inverse_frequency * (1.0 + math.log(frequency))
                )

    ranked = [(score, prefix) for prefix, score in scores.items()]
    return sorted(ranked, key=lambda item: (-item[0], item[1]))


def ordered_association_starts(
    ranked: list[tuple[float, str]],
    max_candidates: int = 12,
) -> list[list[str]]:
    """Return the strongest learned openings first, in deterministic order."""
    if not ranked or max_candidates <= 0:
        return []
    ordered: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for _, prefix_text in ranked[:max_candidates]:
        prefix = prefix_text.split(SEPARATOR)
        identity = tuple(prefix)
        if len(prefix) >= 2 and identity not in seen:
            ordered.append(prefix)
            seen.add(identity)
    return ordered


def choose_association_start(
    ranked: list[tuple[float, str]],
) -> list[str] | None:
    """Choose one promising opening; retained as a small public helper."""
    candidates = ordered_association_starts(ranked, max_candidates=1)
    return candidates[0] if candidates else None


def _generate_from_prefix(
    corpora: dict[str, Any],
    genre: str,
    prefix: list[str],
    max_words: int,
) -> str | None:
    generated = list(prefix)
    strict_fourgram = isinstance(corpora[genre].get("transitions_4gram"), dict)
    if strict_fourgram and len(generated) < 3:
        return None
    context = tuple(generated[-3:] if strict_fourgram else generated[-2:])
    word_count = sum(
        token not in (".", "!", "?", ",", ";", ":")
        for token in generated
    )

    while word_count < max_words:
        token = next_word(corpora, genre, context)
        if token is None or token == START:
            break
        generated.append(token)
        if token not in (".", "!", "?", ",", ";", ":"):
            word_count += 1
        if token in (".", "!", "?"):
            break
        context = tuple(generated[-3:] if strict_fourgram else generated[-2:])

    # A reply is returned only if the learned chain reaches observed punctuation.
    if not generated or generated[-1] not in (".", "!", "?"):
        return None
    return format_tokens(generated)


def _is_short_conversational_prompt(prompt_tokens: list[str]) -> bool:
    """Recognize short social openers so All styles searches dialogue first."""
    if not prompt_tokens:
        return False
    social_openers = {"hello", "hi", "hey", "greetings"}
    if len(prompt_tokens) <= 5 and prompt_tokens[0] in social_openers:
        return True
    social_phrases = {
        ("how", "are", "you"),
        ("how", "are", "you", "doing"),
        ("how", "do", "you", "do"),
        ("what", "is", "up"),
        ("what's", "up"),
    }
    return tuple(prompt_tokens) in social_phrases


def generate_markov_reply(
    model: dict[str, Any],
    prompt: str = "",
    genre: str = "all",
    max_words: int = 48,
) -> str | None:
    corpora = model["corpora"]
    if genre not in ("all", *corpora.keys()):
        raise ValueError(f"Unknown genre: {genre}")

    prompt_tokens = [
        token for token in tokenize(prompt)
        if token not in (".", "!", "?", ",", ";", ":")
    ]
    if not prompt_tokens:
        return None

    if genre == "all":
        ranked_by_genre = {
            name: ranked
            for name, data in corpora.items()
            if (ranked := rank_association_starts(data, prompt_tokens))
        }
        if not ranked_by_genre:
            return None

        preferred = [
            name for name in ("humorous_conversation", "drama")
            if name in ranked_by_genre
        ]
        remaining = [
            name for name in ranked_by_genre
            if name not in preferred
        ]
        remaining.sort(
            key=lambda name: (-ranked_by_genre[name][0][0], name)
        )
        if _is_short_conversational_prompt(prompt_tokens):
            genre_order = preferred + remaining
        else:
            genre_order = sorted(
                ranked_by_genre,
                key=lambda name: (-ranked_by_genre[name][0][0], name),
            )
    else:
        genre_order = [genre]
        ranked_by_genre = {
            genre: rank_association_starts(corpora[genre], prompt_tokens)
        }

    for selected_genre in genre_order:
        ranked = ranked_by_genre.get(selected_genre, [])
        for prefix in ordered_association_starts(ranked):
            reply = _generate_from_prefix(
                corpora, selected_genre, prefix, max_words
            )
            if reply is not None:
                return reply
    return None



def _contains_token_sequence(tokens: list[str], sequence: tuple[str, ...]) -> bool:
    if not sequence or len(sequence) > len(tokens):
        return False
    width = len(sequence)
    return any(tuple(tokens[index:index + width]) == sequence
               for index in range(len(tokens) - width + 1))


def rank_sentence_candidates(
    corpus_data: dict[str, Any],
    prompt_tokens: list[str],
    max_words: int = 48,
) -> list[tuple[float, str]]:
    """Rank complete learned sentences by weighted query coverage and phrase overlap."""
    raw_sentences = corpus_data.get("sentence_index")
    if not isinstance(raw_sentences, list) or not raw_sentences:
        return []

    prompt = [
        token for token in prompt_tokens
        if token not in (".", "!", "?", ",", ";", ":")
    ]
    if not prompt:
        return []

    # Content words carry most of the score. For short social phrases made only
    # of function words, retain the complete phrase and require stronger coverage.
    informative = [token for token in prompt if token not in RETRIEVAL_STOPWORDS]
    query_terms = list(dict.fromkeys(informative or prompt))
    if not query_terms:
        return []

    total_sentences = len(raw_sentences)
    document_frequency = corpus_data.get("sentence_document_frequency")
    if not isinstance(document_frequency, dict):
        document_frequency = {}
        for raw in raw_sentences:
            if isinstance(raw, str):
                terms = set(
                    token for token in tokenize(raw)
                    if token not in (".", "!", "?", ",", ";", ":")
                )
                for term in terms:
                    document_frequency[term] = document_frequency.get(term, 0) + 1

    weights = {
        term: math.log((total_sentences + 1) /
                       (max(0, int(document_frequency.get(term, 0))) + 1)) + 0.15
        for term in query_terms
    }
    total_weight = sum(weights.values()) or 1.0
    query_bigrams = [
        tuple(prompt[index:index + 2])
        for index in range(len(prompt) - 1)
    ]
    ranked: list[tuple[float, str]] = []
    seen: set[str] = set()

    for raw_sentence in raw_sentences:
        if not isinstance(raw_sentence, str):
            continue
        sentence = " ".join(raw_sentence.split()).strip()
        identity = sentence.casefold()
        if not sentence or identity in seen:
            continue
        seen.add(identity)

        tokens = tokenize(sentence)
        lexical_tokens = [
            token for token in tokens
            if token not in (".", "!", "?", ",", ";", ":")
        ]
        if not lexical_tokens or len(lexical_tokens) > max_words:
            continue
        if not tokens or tokens[-1] not in (".", "!", "?"):
            continue

        sentence_terms = set(lexical_tokens)
        matched_terms = sentence_terms.intersection(query_terms)
        coverage = len(matched_terms) / len(query_terms)
        if len(query_terms) > 1 and coverage < 0.55:
            continue
        if len(query_terms) == 1 and not matched_terms:
            continue

        weighted_coverage = (
            sum(weights[term] for term in matched_terms) / total_weight
        )
        bigram_fraction = 0.0
        if query_bigrams:
            bigram_hits = sum(
                _contains_token_sequence(lexical_tokens, bigram)
                for bigram in query_bigrams
            )
            bigram_fraction = bigram_hits / len(query_bigrams)
        phrase_match = float(
            len(prompt) >= 2
            and _contains_token_sequence(lexical_tokens, tuple(prompt))
        )

        score = (
            0.72 * weighted_coverage
            + 0.18 * bigram_fraction
            + 0.10 * phrase_match
        )
        # Prefer the more concise complete sentence when relevance is tied.
        score -= min(100, max(0, len(lexical_tokens) - len(prompt))) * 0.0005
        if score >= 0.30:
            ranked.append((score, sentence))

    return sorted(ranked, key=lambda item: (-item[0], item[1].casefold()))


def generate_reply(
    model: dict[str, Any],
    prompt: str = "",
    genre: str = "all",
    max_words: int = 48,
) -> str | None:
    """Return one complete training sentence that best matches the user's message."""
    corpora = model.get("corpora")
    if not isinstance(corpora, dict) or not corpora:
        return None
    if genre not in ("all", *corpora.keys()):
        raise ValueError(f"Unknown genre: {genre}")

    prompt_tokens = [
        token for token in tokenize(prompt)
        if token not in (".", "!", "?", ",", ";", ":")
    ]
    if not prompt_tokens:
        return None

    corpus_names = list(corpora) if genre == "all" else [genre]
    candidates: list[tuple[float, str]] = []
    for name in corpus_names:
        candidates.extend(
            rank_sentence_candidates(corpora[name], prompt_tokens, max_words)
        )
    if not candidates:
        return None

    candidates.sort(key=lambda item: (-item[0], item[1].casefold()))
    return candidates[0][1]



def print_model_info(model: dict[str, Any]) -> None:
    summary = model.get("summary", {})
    print("\nTinAI model information")
    print(f"  Books: {summary.get('books', 'unknown')}")
    training_words = summary.get("training_words")
    if isinstance(training_words, int):
        print(f"  Training words: {training_words:,}")
    else:
        print("  Training words: unknown")
    print(f"  Genres: {summary.get('genres', len(model['corpora']))}")
    for name, data in model["corpora"].items():
        print(
            f"  {name}: {data.get('training_words', 0):,} words, "
            f"{data.get('context_count', 0):,} contexts"
        )
    print()

def train_action() -> None:
    try:
        train_model(ROOT)
    except Exception as exc:
        print(f"\nTraining failed: {exc}")
        print("Check your internet connection and try again.")
        input("\nPress Enter to return...")
        return
    input("\nTraining finished. Press Enter to continue...")

def chat_action(default_genre: str = "all") -> None:
    try:
        model = load_model()
    except (OSError, ValueError) as exc:
        print(exc)
        input("\nPress Enter to return...")
        return

    genre = default_genre if default_genre in ("all", *model["corpora"].keys()) else "all"
    print("\nTIN AI CHAT")
    print("Type a message. Commands: /genre, /info, /quit")
    print(f"Current genre: {genre}\n")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nLeaving chat.")
            return
        if not prompt:
            continue
        if prompt.lower() in ("/quit", "/exit"):
            return
        if prompt.lower() == "/info":
            print_model_info(model)
            continue
        if prompt.lower().startswith("/genre"):
            parts = prompt.split(maxsplit=1)
            if len(parts) == 1:
                print("Genres: " + ", ".join(("all", *model["corpora"].keys())))
            else:
                requested = parts[1].strip().lower()
                if requested in ("all", *model["corpora"].keys()):
                    genre = requested
                    print(f"Genre changed to {genre}.")
                else:
                    print("That genre is not available.")
            continue
        try:
            reply = generate_reply(model, prompt, genre)
            if reply is None:
                print("No learned association found in the selected corpus.\n")
            else:
                print(f"TinAI: {reply}\n")
        except (KeyError, TypeError, ValueError) as exc:
            print(f"Generation error: {exc}")

def main() -> None:
    parser = argparse.ArgumentParser(description="TinAI: local English text learner")
    parser.add_argument("--train", action="store_true", help="download corpora and train")
    parser.add_argument("--chat", action="store_true", help="start chat")
    parser.add_argument("--genre", default="all", choices=GENRES, help="generation genre")
    args = parser.parse_args()

    if args.train:
        train_model(ROOT)
        return
    if args.chat:
        chat_action(args.genre)
        return

    print("=" * 48)
    print("                 T I N   A I")
    print("       Human-text language learning experiment")
    print("=" * 48)
    while True:
        print("\n[1] Train / update model")
        print("[2] Chat with TinAI")
        print("[3] Model information")
        print("[4] Exit")
        choice = input("\nChoose: ").strip()
        if choice == "1":
            train_action()
        elif choice == "2":
            chat_action()
        elif choice == "3":
            try:
                print_model_info(load_model())
            except (OSError, ValueError) as exc:
                print(exc)
            input("Press Enter to continue...")
        elif choice == "4":
            print("Goodbye.")
            break
        else:
            print("Please choose 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
