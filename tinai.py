"""TinAI's first interactive English-generation prototype."""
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
    if (
        model.get("format_version") != 3
        or model.get("model_type") != "word_fourgram_markov_with_learned_associations"
        or not model.get("corpora")
    ):
        raise ValueError("This TinAI build needs a newly trained association model. Open Training and train again.")
    return model

def weighted_token(options: list[list[Any]]) -> str | None:
    total = sum(int(item[1]) for item in options)
    if total <= 0:
        return None
    pick = random.randrange(total)
    for token, count in options:
        pick -= int(count)
        if pick < 0:
            return str(token)
    return str(options[-1][0])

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
    """Rank learned sentence openings by their co-occurrence with the full prompt."""
    associations = corpus_data.get("associations", {})
    sentence_count = max(1, int(corpus_data.get("sentence_count", 1)))
    scores: dict[str, float] = {}

    for term in set(prompt_tokens) - RETRIEVAL_STOPWORDS:
        options = associations.get(term)
        if not options:
            continue
        document_frequency = sum(max(0, int(item[1])) for item in options)
        if document_frequency <= 0:
            continue
        inverse_frequency = math.log(
            (sentence_count + 1) / (document_frequency + 1)
        )
        # Stopwords were excluded above; IDF now filters other corpus-common terms.
        if inverse_frequency < 0.6:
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
    """Return promising learned openings in weighted random order, without repeats."""
    if not ranked or max_candidates <= 0:
        return []
    best_score = ranked[0][0]
    candidates = [
        item for item in ranked[:max_candidates]
        if item[0] >= best_score * 0.85
    ]
    ordered: list[list[str]] = []
    while candidates:
        weights = [max(1, int(score * 1000)) for score, _ in candidates]
        selected_index = random.choices(
            range(len(candidates)), weights=weights, k=1
        )[0]
        _, prefix_text = candidates.pop(selected_index)
        prefix = prefix_text.split(SEPARATOR)
        if len(prefix) >= 2:
            ordered.append(prefix)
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


def generate_reply(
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
        # Compare actual retrieval scores instead of treating every weak match equally.
        ranked_by_genre = {}
        for name, data in corpora.items():
            ranked = rank_association_starts(data, prompt_tokens)
            if ranked:
                ranked_by_genre[name] = ranked
        if not ranked_by_genre:
            return None
        selected_genre = max(
            ranked_by_genre,
            key=lambda name: ranked_by_genre[name][0][0],
        )
        ranked = ranked_by_genre[selected_genre]
    else:
        selected_genre = genre
        ranked = rank_association_starts(corpora[selected_genre], prompt_tokens)

    # Some high-ranking openings have incomplete transition chains. Try other
    # similarly relevant learned openings before declaring that no reply is available.
    for prefix in ordered_association_starts(ranked):
        reply = _generate_from_prefix(corpora, selected_genre, prefix, max_words)
        if reply is not None:
            return reply
    return None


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
