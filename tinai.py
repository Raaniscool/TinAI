"""TinAI's first interactive English-generation prototype."""
from __future__ import annotations

import argparse
import json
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

def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "TinAI has not been trained yet. Choose Train from the menu first."
        )
    with MODEL_PATH.open("r", encoding="utf-8") as handle:
        model = json.load(handle)
    if model.get("format_version") != 1 or not model.get("corpora"):
        raise ValueError("The saved model is not a supported TinAI model. Train again.")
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
    context: tuple[str, str],
) -> str | None:
    key = context[0] + SEPARATOR + context[1]
    if genre == "all":
        available = [
            corpora[name]["transitions"][key]
            for name in corpora
            if key in corpora[name]["transitions"]
        ]
        # Pick a genre first, so the largest dataset cannot swamp the others.
        if not available:
            return None
        return weighted_token(random.choice(available))
    transitions = corpora[genre]["transitions"]
    options = transitions.get(key)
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

def generate_reply(
    model: dict[str, Any],
    prompt: str = "",
    genre: str = "all",
    max_words: int = 48,
) -> str:
    corpora = model["corpora"]
    if genre not in ("all", *corpora.keys()):
        raise ValueError(f"Unknown genre: {genre}")

    prompt_tokens = tokenize(prompt)
    if len(prompt_tokens) >= 2:
        context = (prompt_tokens[-2], prompt_tokens[-1])
    else:
        context = (START, START)

    # "all" chooses one genre for the whole reply. This avoids style-switching
    # after every word while still giving every genre an equal chance over time.
    selected_genre = genre
    if genre == "all":
        context_key = context[0] + SEPARATOR + context[1]
        matching = [
            name for name in corpora
            if context_key in corpora[name]["transitions"]
        ]
        selected_genre = random.choice(matching or list(corpora.keys()))

    # Use the prompt only when the selected genre has actually observed the context.
    if next_word(corpora, selected_genre, context) is None:
        context = (START, START)

    generated: list[str] = []
    attempts = 0
    while len([token for token in generated if token not in (".", "!", "?", ",", ";", ":")]) < max_words and attempts < max_words * 5:
        attempts += 1
        token = next_word(corpora, selected_genre, context)
        if token is None:
            context = (START, START)
            continue
        if token == START:
            context = (START, START)
            continue
        generated.append(token)
        if token in (".", "!", "?"):
            # Return one complete sentence per turn instead of looping into
            # another sentence and sometimes repeating the same opening.
            break
        else:
            context = (context[1], token)

    if not generated:
        return "I do not know how to continue that yet."
    result = format_tokens(generated)
    if result and result[-1] not in ".!?":
        result += "."
    return result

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
