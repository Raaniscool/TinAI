"""TinAI desktop application with Chat, Training, Corpora, Settings, and Model tabs."""
from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from tinai import generate_reply
from train import BOOK_LIMIT, load_manifest, manifest_fingerprint, train_model
from update_manager import current_version, download_update, get_latest_release, is_newer_version

GENRES = {
    "All styles": "all",
    "Narrative fiction": "fiction",
    "Drama and dialogue": "drama",
    "Civic essays": "civic_essays",
    "General exposition": "expository",
    "Memoirs and life stories": "memoirs_and_life_writing",
    "Diaries and journals": "diaries_and_journals",
    "Letters and correspondence": "letters_and_correspondence",
    "Travel and exploration": "travel_and_exploration",
    "Philosophy and ethics": "philosophy_and_ethics",
    "Poetry": "poetry",
    "Folklore and fables": "folklore_and_fables",
    "Nature and field notes": "nature_and_field_observation",
    "Astronomy and space science": "astronomy_and_space_science",
    "Social observation": "social_observation",
    "Economics and commerce": "economics_and_commerce",
    "Cooking and food writing": "cooking_and_food_writing",
    "English grammar and style": "english_grammar_and_style",
    "Biology and evolution": "biology_and_evolution",
    "Historical narrative": "historical_narrative",
    "Humorous conversation": "humorous_conversation",
    "Everyday and adventure fiction": "everyday_adventure_fiction",
    "My TXT documents": "custom_texts",
}
GENRE_LABELS = {value: label for label, value in GENRES.items()}
REPLY_LENGTHS = ("12", "24", "48", "80")
DEFAULT_SETTINGS: dict[str, Any] = {
    "theme": "Dark",
    "default_genre": "all",
    "reply_words": 24,
    "save_chat_history": False,
    "ask_before_training": True,
}

def resource_root() -> Path:
    """Read the bundled corpus manifest from PyInstaller's extraction folder."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent

def user_data_root() -> Path:
    """Keep mutable files in a writable per-user Windows data directory."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TinAI"
    return Path.home() / ".tinai"

RESOURCE_ROOT = resource_root()
DATA_ROOT = user_data_root()
MODEL_PATH = DATA_ROOT / "models" / "tinai_model.json"
SETTINGS_PATH = DATA_ROOT / "settings.json"
HISTORY_PATH = DATA_ROOT / "chat_history.json"
CUSTOM_SOURCES_PATH = DATA_ROOT / "custom_txt_sources.json"

def load_custom_txt_sources(path: Path = CUSTOM_SOURCES_PATH) -> list[str]:
    """Load remembered local TXT source paths."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return []
    if not isinstance(saved, list):
        return []
    sources: list[str] = []
    seen: set[str] = set()
    for item in saved:
        if not isinstance(item, str) or Path(item).suffix.lower() != ".txt":
            continue
        identity = os.path.normcase(os.path.abspath(os.path.expanduser(item)))
        if identity not in seen:
            sources.append(item)
            seen.add(identity)
    return sources


def save_custom_txt_sources(paths: list[str], path: Path = CUSTOM_SOURCES_PATH) -> None:
    """Persist selected TXT paths without moving or changing the source files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(paths, indent=2), encoding="utf-8")
    temporary.replace(path)

def expected_book_ids() -> list[int]:
    manifest = load_manifest(RESOURCE_ROOT)
    return sorted(
        int(book["id"])
        for details in manifest.values()
        for book in details["books"]
    )

def model_matches_current_library(model: dict[str, Any]) -> bool:
    if not isinstance(model, dict):
        return False
    summary = model.get("summary")
    corpora = model.get("corpora")
    if not isinstance(summary, dict) or not isinstance(corpora, dict) or not corpora:
        return False
    if any(
        not isinstance(part, dict)
        or not isinstance(part.get("sentence_index"), list)
        or not isinstance(part.get("sentence_document_frequency"), dict)
        for part in corpora.values()
    ):
        return False
    return (
        model.get("format_version") == 4
        and model.get("model_type") == "sentence_retrieval_with_fourgram_markov_baseline"
        and summary.get("book_ids", []) == expected_book_ids()
        and summary.get("library_fingerprint") == manifest_fingerprint(load_manifest(RESOURCE_ROOT))
    )

def load_saved_model() -> dict[str, Any] | None:
    """Load the user's model, installing the bundled pretrained model if needed."""
    local_model: dict[str, Any] | None = None
    local_error: Exception | None = None
    if MODEL_PATH.is_file():
        try:
            with MODEL_PATH.open("r", encoding="utf-8") as handle:
                candidate = json.load(handle)
            if (
                isinstance(candidate, dict)
                and candidate.get("format_version") == 4
                and candidate.get("model_type") == "sentence_retrieval_with_fourgram_markov_baseline"
                and isinstance(candidate.get("corpora"), dict)
                and candidate.get("corpora")
            ):
                local_model = candidate
            else:
                local_error = ValueError(
                    "The saved TinAI model uses an older or unsupported format."
                )
        except (OSError, json.JSONDecodeError) as exc:
            local_error = exc

    if local_model and model_matches_current_library(local_model):
        return local_model

    bundled_path = RESOURCE_ROOT / "models" / "tinai_model.json"
    if bundled_path.is_file():
        with bundled_path.open("r", encoding="utf-8") as handle:
            bundled_model = json.load(handle)
        if not isinstance(bundled_model, dict) or not model_matches_current_library(bundled_model):
            raise ValueError(
                "The bundled pretrained model does not match the corpus library in this app. "
                "Rebuild the desktop app so its model and corpus files are from the same version."
            )
        # Preserve the user's separately trained TXT corpus when the built-in
        # Gutenberg library changes between desktop releases.
        if local_model:
            local_corpora = local_model.get("corpora", {})
            custom_corpus = local_corpora.get("custom_texts") if isinstance(local_corpora, dict) else None
            if isinstance(custom_corpus, dict):
                bundled_model["corpora"]["custom_texts"] = custom_corpus
                bundled_summary = dict(bundled_model.get("summary", {}))
                custom_files = custom_corpus.get("source_files", [])
                custom_words = int(custom_corpus.get("training_words", 0))
                bundled_summary["books"] = int(bundled_summary.get("books", 0)) + int(custom_corpus.get("book_count", 0))
                bundled_summary["training_words"] = int(bundled_summary.get("training_words", 0)) + custom_words
                bundled_summary["genres"] = len(bundled_model["corpora"])
                bundled_summary["custom_text_files"] = custom_files
                bundled_summary["custom_text_training_words"] = custom_words
                bundled_summary["source"] = "Project Gutenberg original plain-text ebooks + user-selected local TXT files"
                bundled_model["summary"] = bundled_summary

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".tmp")
        temporary.write_text(
            json.dumps(bundled_model, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary.replace(MODEL_PATH)
        return bundled_model

    if local_model:
        # Source checkouts without a packaged pretrained file can still use an older
        # saved model, while the UI clearly marks its library revision as outdated.
        return local_model
    if local_error:
        raise ValueError(f"Could not load a usable saved TinAI model: {local_error}") from local_error
    return None

def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    try:
        with path.open("r", encoding="utf-8") as handle:
            saved = json.load(handle)
    except FileNotFoundError:
        return settings
    except (OSError, json.JSONDecodeError):
        return settings
    if not isinstance(saved, dict):
        return settings
    if saved.get("theme") in ("Dark", "Light"):
        settings["theme"] = saved["theme"]
    if saved.get("default_genre") in set(GENRES.values()):
        settings["default_genre"] = saved["default_genre"]
    try:
        reply_words = int(saved.get("reply_words", settings["reply_words"]))
        if reply_words in (12, 24, 48, 80):
            settings["reply_words"] = reply_words
    except (TypeError, ValueError):
        pass
    for key in ("save_chat_history", "ask_before_training"):
        if isinstance(saved.get(key), bool):
            settings[key] = saved[key]
    return settings

def save_settings(settings: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {key: settings.get(key, default) for key, default in DEFAULT_SETTINGS.items()}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    temporary.replace(path)

class QueueWriter:
    """Send training output safely from a worker thread to the Tk event loop."""
    def __init__(self, send: Callable[[str], None]) -> None:
        self.send = send

    def write(self, value: str) -> int:
        if value:
            self.send(value)
        return len(value)

    def flush(self) -> None:
        pass

class TinAIApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("TinAI")
        self.geometry("1180x790")
        self.minsize(900, 650)
        self.configure(bg="#101722")

        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.model: dict[str, Any] | None = None
        self.training = False
        self.custom_txt_sources = load_custom_txt_sources()
        self.training_total = len(expected_book_ids()) + len(self.custom_txt_sources)
        self.training_completed = 0
        self.training_log_buffer = ""
        self.chat_history: list[dict[str, str]] = []
        self.settings = load_settings()

        self.theme_var = tk.StringVar(value=self.settings["theme"])
        self.default_genre_var = tk.StringVar(
            value=GENRE_LABELS.get(self.settings["default_genre"], "All styles")
        )
        self.reply_words_var = tk.StringVar(value=str(self.settings["reply_words"]))
        self.save_history_var = tk.BooleanVar(value=self.settings["save_chat_history"])
        self.confirm_training_var = tk.BooleanVar(value=self.settings["ask_before_training"])
        self.chat_genre_var = tk.StringVar(value=self.default_genre_var.get())
        self.chat_reply_words_var = tk.StringVar(value=str(self.settings["reply_words"]))
        self.status_var = tk.StringVar(value="Starting TinAI...")
        self.app_version = current_version(RESOURCE_ROOT)
        self.update_status_var = tk.StringVar(value=f"Installed version: {self.app_version}")
        self.update_in_progress = False
        self.training_status_var = tk.StringVar(value="Ready to train")
        self.corpus_count_var = tk.StringVar(value=str(len(load_manifest(RESOURCE_ROOT))))
        self.book_count_var = tk.StringVar(value=str(self.training_total))
        self.model_status_var = tk.StringVar(value="Not trained yet")
        self.log_window_open = False

        self._configure_styles()
        self._build_interface()
        self._load_model()
        self._load_chat_history()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_events)

    def _palette(self) -> dict[str, str]:
        if self.settings.get("theme") == "Light":
            return {
                "bg": "#eef2f7",
                "panel": "#ffffff",
                "panel_alt": "#f5f7fb",
                "text": "#172334",
                "muted": "#607086",
                "input": "#ffffff",
                "input_text": "#172334",
                "border": "#d4dce7",
                "accent": "#376dd6",
                "accent_hover": "#2859b8",
                "success": "#16845b",
            }
        return {
            "bg": "#101722",
            "panel": "#1a2636",
            "panel_alt": "#111b29",
            "text": "#e9eff8",
            "muted": "#9eacc0",
            "input": "#111b29",
            "input_text": "#e8eef7",
            "border": "#2a394d",
            "accent": "#5b8def",
            "accent_hover": "#477bdc",
            "success": "#55c79a",
        }

    def _configure_styles(self) -> None:
        palette = self._palette()
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=palette["bg"])
        style.configure("Panel.TFrame", background=palette["panel"])
        style.configure("TLabel", background=palette["bg"], foreground=palette["text"])
        style.configure("Muted.TLabel", background=palette["bg"], foreground=palette["muted"])
        style.configure("Panel.TLabel", background=palette["panel"], foreground=palette["text"])
        style.configure("Title.TLabel", background=palette["bg"], foreground=palette["text"], font=("Segoe UI", 25, "bold"))
        style.configure("Section.TLabel", background=palette["panel"], foreground=palette["text"], font=("Segoe UI", 14, "bold"))
        style.configure("CardValue.TLabel", background=palette["panel"], foreground=palette["accent"], font=("Segoe UI", 23, "bold"))
        style.configure("TButton", padding=(12, 8), font=("Segoe UI", 10))
        style.configure("Accent.TButton", background=palette["accent"], foreground="#ffffff", padding=(14, 9), font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", palette["accent_hover"]), ("disabled", palette["border"])])
        style.configure("TNotebook", background=palette["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", background=palette["panel_alt"], foreground=palette["muted"], padding=(18, 11), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", palette["panel"])], foreground=[("selected", palette["text"])])
        style.configure("Treeview", background=palette["input"], fieldbackground=palette["input"], foreground=palette["text"], rowheight=27, borderwidth=0)
        style.configure("Treeview.Heading", background=palette["panel"], foreground=palette["text"], font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", palette["accent"])], foreground=[("selected", "#ffffff")])
        style.configure("TCombobox", fieldbackground=palette["input"], background=palette["panel"], foreground=palette["text"], arrowcolor=palette["text"], padding=6)
        style.configure("Horizontal.TProgressbar", troughcolor=palette["border"], background=palette["accent"])

    def _build_interface(self) -> None:
        palette = self._palette()
        shell = ttk.Frame(self, padding=(20, 15))
        shell.pack(fill="both", expand=True)

        header = ttk.Frame(shell)
        header.pack(fill="x", pady=(0, 12))
        brand = ttk.Frame(header)
        brand.pack(side="left", fill="x", expand=True)
        ttk.Label(brand, text="TIN AI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            brand,
            text="An experimental English learner trained on human-written texts",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(1, 0))
        ttk.Label(header, textvariable=self.status_var, style="Muted.TLabel", wraplength=330).pack(side="right", padx=(12, 0))

        self.notebook = ttk.Notebook(shell)
        self.notebook.pack(fill="both", expand=True)
        self.chat_tab = ttk.Frame(self.notebook, padding=15)
        self.training_tab = ttk.Frame(self.notebook, padding=15)
        self.corpora_tab = ttk.Frame(self.notebook, padding=15)
        self.settings_tab = ttk.Frame(self.notebook, padding=15)
        self.model_tab = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.chat_tab, text="  Chat  ")
        self.notebook.add(self.training_tab, text="  Training  ")
        self.notebook.add(self.corpora_tab, text="  Corpora  ")
        self.notebook.add(self.settings_tab, text="  Settings  ")
        self.notebook.add(self.model_tab, text="  Model  ")

        self._build_chat_tab()
        self._build_training_tab()
        self._build_corpora_tab()
        self._build_settings_tab()
        self._build_model_tab()

        footer = ttk.Frame(shell)
        footer.pack(fill="x", pady=(10, 0))
        ttk.Label(footer, text=f"Local workspace: {DATA_ROOT}", style="Muted.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Open workspace", command=self.open_data_folder).pack(side="right")

    def _make_text(self, parent: tk.Widget, height: int = 8, font: tuple[Any, ...] = ("Segoe UI", 10)) -> tk.Text:
        palette = self._palette()
        widget = tk.Text(
            parent,
            wrap="word",
            bg=palette["input"],
            fg=palette["input_text"],
            insertbackground=palette["text"],
            selectbackground=palette["accent"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=palette["border"],
            padx=12,
            pady=10,
            font=font,
            height=height,
        )
        return widget

    def _build_chat_tab(self) -> None:
        palette = self._palette()
        toolbar = ttk.Frame(self.chat_tab)
        toolbar.pack(fill="x", pady=(0, 10))
        ttk.Label(toolbar, text="Conversation", style="Section.TLabel").pack(side="left")
        ttk.Label(toolbar, text="Style", style="Muted.TLabel").pack(side="right", padx=(12, 6))
        self.chat_genre_picker = ttk.Combobox(
            toolbar,
            textvariable=self.chat_genre_var,
            values=list(GENRES.keys()),
            state="readonly",
            width=29,
        )
        self.chat_genre_picker.pack(side="right")
        ttk.Label(toolbar, text="Reply size", style="Muted.TLabel").pack(side="right", padx=(12, 6))
        self.chat_reply_picker = ttk.Combobox(
            toolbar,
            textvariable=self.chat_reply_words_var,
            values=REPLY_LENGTHS,
            state="readonly",
            width=6,
        )
        self.chat_reply_picker.pack(side="right")

        chat_frame = ttk.Frame(self.chat_tab)
        chat_frame.pack(fill="both", expand=True)
        self.chat_text = self._make_text(chat_frame, height=20, font=("Segoe UI", 11))
        self.chat_text.configure(state="disabled")
        self.chat_scroll = ttk.Scrollbar(chat_frame, orient="vertical", command=self.chat_text.yview)
        self.chat_text.configure(yscrollcommand=self.chat_scroll.set)
        self.chat_text.pack(side="left", fill="both", expand=True)
        self.chat_scroll.pack(side="right", fill="y")
        self.chat_text.tag_configure("tinai", foreground=palette["accent"], font=("Segoe UI", 11, "bold"))
        self.chat_text.tag_configure("you", foreground=palette["success"], font=("Segoe UI", 11, "bold"))
        self.chat_text.tag_configure("system", foreground=palette["muted"], font=("Segoe UI", 9, "italic"))

        input_frame = ttk.Frame(self.chat_tab)
        input_frame.pack(fill="x", pady=(12, 0))
        self.prompt_var = tk.StringVar()
        self.prompt_entry = ttk.Entry(input_frame, textvariable=self.prompt_var, font=("Segoe UI", 11))
        self.prompt_entry.pack(side="left", fill="x", expand=True, ipady=8)
        self.prompt_entry.bind("<Return>", self._enter_pressed)
        self.send_button = ttk.Button(input_frame, text="Send", style="Accent.TButton", command=self.send_message)
        self.send_button.pack(side="left", padx=(8, 0))
        actions = ttk.Frame(self.chat_tab)
        actions.pack(fill="x", pady=(9, 0))
        ttk.Button(actions, text="Clear conversation", command=self.clear_chat).pack(side="left")
        ttk.Button(actions, text="Export conversation", command=self.export_chat).pack(side="left", padx=(8, 0))
        ttk.Label(actions, text="TinAI generates from learned word patterns; it does not understand meaning yet.", style="Muted.TLabel").pack(side="right")

    def _build_training_tab(self) -> None:
        palette = self._palette()
        ttk.Label(self.training_tab, text="Training centre", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            self.training_tab,
            text="Download human-written source texts, build TinAI's language model, and inspect training output.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(3, 14))

        cards = ttk.Frame(self.training_tab)
        cards.pack(fill="x", pady=(0, 14))
        self._metric_card(cards, "Separate corpora", self.corpus_count_var, 0)
        self._metric_card(cards, "Training sources", self.book_count_var, 1)
        self._metric_card(cards, "Words per book", tk.StringVar(value=f"{BOOK_LIMIT:,} max"), 2)

        action_row = ttk.Frame(self.training_tab, style="Panel.TFrame", padding=14)
        action_row.pack(fill="x", pady=(0, 12))
        info = ttk.Frame(action_row, style="Panel.TFrame")
        info.pack(side="left", fill="x", expand=True)
        ttk.Label(info, text="Full library training", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(
            info,
            text="Each source is processed separately. Existing downloads are reused.",
            style="Panel.TLabel",
        ).pack(anchor="w", pady=(4, 0))
        self.train_button = ttk.Button(action_row, text="Start training", style="Accent.TButton", command=self.start_training)
        self.train_button.pack(side="right")

        custom_frame = ttk.Frame(self.training_tab, style="Panel.TFrame", padding=10)
        custom_frame.pack(fill="x", pady=(0, 10))
        custom_header = ttk.Frame(custom_frame, style="Panel.TFrame")
        custom_header.pack(fill="x")
        ttk.Label(
            custom_header,
            text="Additional TXT documents",
            style="Panel.TLabel",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")
        self.browse_custom_sources_button = ttk.Button(
            custom_header, text="Browse TXT files...", command=self.add_custom_txt_files
        )
        self.browse_custom_sources_button.pack(side="right")
        ttk.Label(
            custom_frame,
            text=f"Select one or more .txt files. Each file contributes up to {BOOK_LIMIT:,} words to a separate corpus.",
            style="Panel.TLabel",
        ).pack(anchor="w", pady=(3, 6))
        list_area = ttk.Frame(custom_frame, style="Panel.TFrame")
        list_area.pack(fill="x")
        palette = self._palette()
        self.custom_sources_list = tk.Listbox(
            list_area,
            height=3,
            selectmode="extended",
            bg=palette["input"],
            fg=palette["input_text"],
            selectbackground=palette["accent"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=palette["border"],
            activestyle="none",
            font=("Segoe UI", 9),
        )
        self.custom_sources_list.pack(side="left", fill="x", expand=True)
        custom_scroll = ttk.Scrollbar(list_area, orient="vertical", command=self.custom_sources_list.yview)
        self.custom_sources_list.configure(yscrollcommand=custom_scroll.set)
        custom_scroll.pack(side="right", fill="y")
        source_actions = ttk.Frame(custom_frame, style="Panel.TFrame")
        source_actions.pack(fill="x", pady=(6, 0))
        self.custom_source_count_var = tk.StringVar(value="")
        ttk.Label(source_actions, textvariable=self.custom_source_count_var, style="Panel.TLabel").pack(side="left")
        self.remove_custom_sources_button = ttk.Button(
            source_actions, text="Remove selected", command=self.remove_custom_txt_files
        )
        self.remove_custom_sources_button.pack(side="right")
        self.clear_custom_sources_button = ttk.Button(
            source_actions, text="Clear list", command=self.clear_custom_txt_files
        )
        self.clear_custom_sources_button.pack(side="right", padx=(0, 6))
        self._refresh_custom_source_list()
        self.training_status_label = ttk.Label(self.training_tab, textvariable=self.training_status_var, style="Muted.TLabel")
        self.training_status_label.pack(anchor="w", pady=(2, 6))
        self.training_progress = ttk.Progressbar(self.training_tab, mode="determinate", maximum=max(1, self.training_total))
        self.training_progress.pack(fill="x", pady=(0, 12))

        log_header = ttk.Frame(self.training_tab)
        log_header.pack(fill="x", pady=(0, 6))
        ttk.Label(log_header, text="Training log", style="Section.TLabel").pack(side="left")
        ttk.Button(log_header, text="Clear log", command=self.clear_training_log).pack(side="right")
        log_frame = ttk.Frame(self.training_tab)
        log_frame.pack(fill="both", expand=True)
        self.training_log = self._make_text(log_frame, height=14, font=("Consolas", 9))
        self.training_log.configure(state="disabled")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.training_log.yview)
        self.training_log.configure(yscrollcommand=log_scroll.set)
        self.training_log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def _metric_card(self, parent: ttk.Frame, label: str, value: tk.StringVar, column: int) -> None:
        card = ttk.Frame(parent, style="Panel.TFrame", padding=(14, 12))
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
        parent.columnconfigure(column, weight=1)
        ttk.Label(card, text=label, style="Panel.TLabel").pack(anchor="w")
        ttk.Label(card, textvariable=value, style="CardValue.TLabel").pack(anchor="w", pady=(4, 0))

    def _build_corpora_tab(self) -> None:
        ttk.Label(self.corpora_tab, text="Corpus library", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            self.corpora_tab,
            text="Select a corpus to inspect its purpose and the human-authored source books it contains.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(3, 12))
        content = ttk.Panedwindow(self.corpora_tab, orient="horizontal")
        content.pack(fill="both", expand=True)

        left = ttk.Frame(content, padding=(0, 0, 10, 0))
        right = ttk.Frame(content)
        content.add(left, weight=1)
        content.add(right, weight=3)
        ttk.Label(left, text="CORPORA", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.corpus_tree = ttk.Treeview(left, show="tree", selectmode="browse")
        self.corpus_tree.pack(fill="both", expand=True)
        self.corpus_descriptions = load_manifest(RESOURCE_ROOT)
        self.corpus_tree_ids: dict[str, str] = {}
        for key, details in self.corpus_descriptions.items():
            label = GENRE_LABELS.get(key, key.replace("_", " ").title())
            iid = self.corpus_tree.insert("", "end", text=label, values=(key,))
            self.corpus_tree_ids[iid] = key
        self.corpus_tree.bind("<<TreeviewSelect>>", self._on_corpus_selected)

        self.corpus_title_var = tk.StringVar(value="Choose a corpus")
        self.corpus_description_var = tk.StringVar(value="Each corpus is trained independently.")
        ttk.Label(right, textvariable=self.corpus_title_var, style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            right,
            textvariable=self.corpus_description_var,
            style="Muted.TLabel",
            wraplength=650,
            justify="left",
        ).pack(anchor="w", pady=(6, 14))
        ttk.Label(right, text="SOURCE BOOKS", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        columns = ("title", "author", "ebook")
        self.book_table = ttk.Treeview(right, columns=columns, show="headings")
        self.book_table.heading("title", text="Title")
        self.book_table.heading("author", text="Author / translator")
        self.book_table.heading("ebook", text="Gutenberg ID")
        self.book_table.column("title", width=290, minwidth=180)
        self.book_table.column("author", width=235, minwidth=150)
        self.book_table.column("ebook", width=100, anchor="center")
        book_scroll = ttk.Scrollbar(right, orient="vertical", command=self.book_table.yview)
        self.book_table.configure(yscrollcommand=book_scroll.set)
        self.book_table.pack(side="left", fill="both", expand=True)
        book_scroll.pack(side="right", fill="y")
        first = self.corpus_tree.get_children()
        if first:
            self.corpus_tree.selection_set(first[0])
            self._display_corpus(self.corpus_tree_ids[first[0]])

    def _build_settings_tab(self) -> None:
        ttk.Label(self.settings_tab, text="Settings", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            self.settings_tab,
            text="Change how TinAI looks, which writing style it starts with, and how local data is handled.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(3, 15))

        appearance = ttk.Frame(self.settings_tab, style="Panel.TFrame", padding=15)
        appearance.pack(fill="x", pady=(0, 10))
        ttk.Label(appearance, text="Appearance", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 10))
        ttk.Label(appearance, text="Color theme", style="Panel.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 18), pady=4)
        ttk.Combobox(appearance, textvariable=self.theme_var, values=("Dark", "Light"), state="readonly", width=18).grid(row=1, column=1, sticky="w", pady=4)

        chat_settings = ttk.Frame(self.settings_tab, style="Panel.TFrame", padding=15)
        chat_settings.pack(fill="x", pady=(0, 10))
        ttk.Label(chat_settings, text="Chat defaults", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 10))
        ttk.Label(chat_settings, text="Default writing style", style="Panel.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 18), pady=4)
        ttk.Combobox(chat_settings, textvariable=self.default_genre_var, values=list(GENRES.keys()), state="readonly", width=30).grid(row=1, column=1, sticky="w", pady=4)
        ttk.Label(chat_settings, text="Default reply size (words)", style="Panel.TLabel").grid(row=2, column=0, sticky="w", padx=(0, 18), pady=4)
        ttk.Combobox(chat_settings, textvariable=self.reply_words_var, values=REPLY_LENGTHS, state="readonly", width=8).grid(row=2, column=1, sticky="w", pady=4)

        privacy = ttk.Frame(self.settings_tab, style="Panel.TFrame", padding=15)
        privacy.pack(fill="x", pady=(0, 10))
        ttk.Label(privacy, text="Local data and training", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Checkbutton(privacy, text="Save chat history on this computer", variable=self.save_history_var).pack(anchor="w", pady=3)
        ttk.Checkbutton(privacy, text="Ask for confirmation before training", variable=self.confirm_training_var).pack(anchor="w", pady=3)
        ttk.Label(
            privacy,
            text="Your chats, downloaded texts, settings, and model stay in your local TinAI workspace.",
            style="Panel.TLabel",
            wraplength=780,
        ).pack(anchor="w", pady=(7, 0))

        updates = ttk.Frame(self.settings_tab, style="Panel.TFrame", padding=15)
        updates.pack(fill="x", pady=(0, 10))
        ttk.Label(updates, text="TinAI updates", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(
            updates,
            text="Check GitHub for the newest desktop version. Your local model, settings, and chat data are kept.",
            style="Panel.TLabel",
            wraplength=780,
        ).pack(anchor="w", pady=(4, 8))
        update_row = ttk.Frame(updates, style="Panel.TFrame")
        update_row.pack(fill="x")
        ttk.Label(update_row, textvariable=self.update_status_var, style="Panel.TLabel").pack(side="left", fill="x", expand=True)
        self.update_button = ttk.Button(update_row, text="Check for updates", style="Accent.TButton", command=self.check_for_updates)
        self.update_button.pack(side="right")

        actions = ttk.Frame(self.settings_tab)
        actions.pack(fill="x", pady=(5, 0))
        ttk.Button(actions, text="Save settings", style="Accent.TButton", command=self.save_settings_from_ui).pack(side="left")
        ttk.Button(actions, text="Reset settings", command=self.reset_settings).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Open data folder", command=self.open_data_folder).pack(side="right")

    def _build_model_tab(self) -> None:
        ttk.Label(self.model_tab, text="Model overview", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            self.model_tab,
            text="Statistics from the model saved on this computer.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(3, 14))
        cards = ttk.Frame(self.model_tab)
        cards.pack(fill="x", pady=(0, 14))
        self.model_books_var = tk.StringVar(value="0")
        self.model_words_var = tk.StringVar(value="0")
        self.model_genres_var = tk.StringVar(value="0")
        self.model_contexts_var = tk.StringVar(value="0")
        self._metric_card(cards, "Books learned", self.model_books_var, 0)
        self._metric_card(cards, "Training words", self.model_words_var, 1)
        self._metric_card(cards, "Corpora learned", self.model_genres_var, 2)
        self._metric_card(cards, "Word contexts", self.model_contexts_var, 3)

        summary = ttk.Frame(self.model_tab, style="Panel.TFrame", padding=15)
        summary.pack(fill="x", pady=(0, 12))
        ttk.Label(summary, text="Model information", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
        self.model_info_text = self._make_text(summary, height=8)
        self.model_info_text.configure(state="disabled")
        self.model_info_text.pack(fill="x")
        ttk.Button(self.model_tab, text="Refresh model information", command=self.refresh_model_info).pack(anchor="e")

    def _append(self, speaker: str, text: str, tag: str, save: bool = False) -> None:
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", speaker + "\n", tag)
        self.chat_text.insert("end", text + "\n\n")
        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")
        if save:
            self.chat_history.append({"speaker": speaker, "text": text, "tag": tag})
            self._persist_chat_history()

    def _persist_chat_history(self) -> None:
        if not self.settings.get("save_chat_history"):
            return
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        temporary = HISTORY_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.chat_history, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(HISTORY_PATH)

    def _load_chat_history(self) -> None:
        if not self.settings.get("save_chat_history") or not HISTORY_PATH.is_file():
            welcome = (
                "Hello. My pretrained model is ready. Send a message to start chatting."
                if self.model else
                "Hello. Train me using the Training tab, then start a conversation."
            )
            self._append("TinAI", welcome, "tinai")
            return
        try:
            saved = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._append("TinAI", "Hello. Your saved conversation could not be loaded.", "tinai")
            return
        if not isinstance(saved, list):
            return
        loaded = 0
        for item in saved[-500:]:
            if not isinstance(item, dict):
                continue
            speaker = str(item.get("speaker", ""))
            text = str(item.get("text", ""))
            tag = "you" if speaker == "You" else "tinai"
            if speaker in ("You", "TinAI") and text:
                self._append(speaker, text, tag, save=False)
                self.chat_history.append({"speaker": speaker, "text": text, "tag": tag})
                loaded += 1
        if loaded == 0:
            welcome = (
                "Hello. My pretrained model is ready. Send a message to start chatting."
                if self.model else
                "Hello. Train me using the Training tab, then start a conversation."
            )
            self._append("TinAI", welcome, "tinai")

    def _load_model(self) -> None:
        try:
            self.model = load_saved_model()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.model = None
            self.status_var.set("Saved model could not be loaded")
            self._append("System", str(exc), "system")
            self.refresh_model_info()
            return
        if self.model:
            summary = self.model.get("summary", {})
            if model_matches_current_library(self.model):
                self.status_var.set(f"Model ready | {summary.get('books', 0)} sources | {summary.get('training_words', 0):,} words")
                self.corpus_count_var.set(str(len(self.model.get("corpora", {}))))
                self.model_status_var.set("Current corpus library")
                self.training_status_var.set(
                    "Pretrained model is ready. You can chat immediately; retraining is optional."
                    if summary.get("pretrained")
                    else "Saved model is ready. Retrain any time to refresh it."
                )
            else:
                self.status_var.set("Model update available")
                self.corpus_count_var.set(str(len(self.model.get("corpora", {}))))
                self.model_status_var.set("Older corpus library - retraining recommended")
                self.training_status_var.set("An updated corpus library is available. Retrain to use all sources.")
        else:
            self.status_var.set("No trained model yet")
            self.corpus_count_var.set(str(len(self.corpus_descriptions)))
            self.model_status_var.set("Not trained yet")
            self.training_status_var.set("Ready to train")
        self.refresh_model_info()

    def _display_corpus(self, key: str) -> None:
        details = self.corpus_descriptions.get(key)
        if not details:
            return
        self.corpus_title_var.set(GENRE_LABELS.get(key, key.replace("_", " ").title()))
        self.corpus_description_var.set(details.get("description", ""))
        for item in self.book_table.get_children():
            self.book_table.delete(item)
        for book in details.get("books", []):
            self.book_table.insert(
                "",
                "end",
                values=(book.get("title", ""), book.get("author", ""), f"#{book.get('id', '')}"),
            )

    def _on_corpus_selected(self, _event: tk.Event[Any]) -> None:
        selected = self.corpus_tree.selection()
        if selected:
            key = self.corpus_tree_ids.get(selected[0])
            if key:
                self._display_corpus(key)

    def _refresh_custom_source_list(self) -> None:
        if not hasattr(self, "custom_sources_list"):
            return
        self.custom_sources_list.delete(0, "end")
        for source in self.custom_txt_sources:
            self.custom_sources_list.insert("end", source)
        count = len(self.custom_txt_sources)
        self.custom_source_count_var.set(
            f"{count} TXT file{'s' if count != 1 else ''} selected"
        )
        self.training_total = len(expected_book_ids()) + count
        self.book_count_var.set(str(self.training_total))
        if hasattr(self, "training_progress"):
            self.training_progress.configure(maximum=max(1, self.training_total))
        if not self.training:
            self.training_status_var.set(
                f"Ready to train | {len(expected_book_ids())} library books + {count} TXT files"
            )

    def add_custom_txt_files(self) -> None:
        if self.training:
            return
        selected = filedialog.askopenfilenames(
            title="Choose TXT documents for TinAI training",
            filetypes=(("Text documents", "*.txt"), ("All files", "*.*")),
        )
        if not selected:
            return
        added = 0
        invalid: list[str] = []
        seen = {
            os.path.normcase(os.path.abspath(os.path.expanduser(item)))
            for item in self.custom_txt_sources
        }
        updated = list(self.custom_txt_sources)
        for item in selected:
            path = Path(item)
            if path.suffix.lower() != ".txt" or not path.is_file():
                invalid.append(path.name)
                continue
            identity = os.path.normcase(os.path.abspath(str(path)))
            if identity not in seen:
                updated.append(str(path.resolve()))
                seen.add(identity)
                added += 1
        try:
            save_custom_txt_sources(updated)
        except OSError as exc:
            messagebox.showerror("Could not save TXT source list", str(exc))
            return
        self.custom_txt_sources = updated
        self._refresh_custom_source_list()
        if invalid:
            messagebox.showwarning(
                "Some files were skipped",
                "TinAI only accepts existing .txt files. Skipped: " + ", ".join(invalid),
            )
        elif added:
            self.status_var.set(f"Added {added} TXT training file(s)")
        else:
            self.status_var.set("Those TXT files were already selected")

    def remove_custom_txt_files(self) -> None:
        selected = list(self.custom_sources_list.curselection())
        if not selected:
            return
        updated = [
            source for index, source in enumerate(self.custom_txt_sources)
            if index not in set(selected)
        ]
        try:
            save_custom_txt_sources(updated)
        except OSError as exc:
            messagebox.showerror("Could not save TXT source list", str(exc))
            return
        self.custom_txt_sources = updated
        self._refresh_custom_source_list()

    def clear_custom_txt_files(self) -> None:
        if not self.custom_txt_sources:
            return
        try:
            save_custom_txt_sources([])
        except OSError as exc:
            messagebox.showerror("Could not save TXT source list", str(exc))
            return
        self.custom_txt_sources = []
        self._refresh_custom_source_list()

    def start_training(self) -> None:
        if self.training:
            return
        if self.confirm_training_var.get():
            if not messagebox.askyesno(
                "Train TinAI",
                f"TinAI will process {len(expected_book_ids())} built-in books across "
                f"{len(self.corpus_descriptions)} built-in corpora, plus {len(self.custom_txt_sources)} selected TXT files. "
                f"Each source is capped at {BOOK_LIMIT:,} training words. First-time built-in library training needs internet access. Start?",
            ):
                return
        self.training = True
        self.training_completed = 0
        self.training_log_buffer = ""
        self.training_progress.configure(maximum=max(1, self.training_total), value=0)
        self.train_button.configure(state="disabled")
        self.send_button.configure(state="disabled")
        self.browse_custom_sources_button.configure(state="disabled")
        self.remove_custom_sources_button.configure(state="disabled")
        self.clear_custom_sources_button.configure(state="disabled")
        self.training_status_var.set(f"Training started | 0 / {self.training_total} sources")
        self.status_var.set("Training in progress")
        self._write_training_log("\n=== New training run ===\n")
        self.notebook.select(self.training_tab)
        threading.Thread(target=self._training_worker, args=(list(self.custom_txt_sources),), daemon=True).start()

    def _training_worker(self, extra_text_paths: list[str]) -> None:
        try:
            DATA_ROOT.mkdir(parents=True, exist_ok=True)
            import contextlib
            writer = QueueWriter(lambda part: self.events.put(("log", part)))
            with contextlib.redirect_stdout(writer):
                output = train_model(RESOURCE_ROOT, data_root=DATA_ROOT, extra_text_paths=extra_text_paths)
            self.events.put(("training_done", str(output)))
        except Exception as exc:
            self.events.put(("training_error", str(exc)))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self._write_training_log(value)
                    self.training_log_buffer += value
                    while "\n" in self.training_log_buffer:
                        line, self.training_log_buffer = self.training_log_buffer.split("\n", 1)
                        if line.strip().startswith("learned "):
                            self.training_completed += 1
                            self.training_progress.configure(value=self.training_completed)
                            self.training_status_var.set(
                                f"Processed {self.training_completed} / {self.training_total} sources"
                            )
                elif kind == "training_done":
                    self.training = False
                    self.train_button.configure(state="normal")
                    self.send_button.configure(state="normal")
                    self.browse_custom_sources_button.configure(state="normal")
                    self.remove_custom_sources_button.configure(state="normal")
                    self.clear_custom_sources_button.configure(state="normal")
                    self.training_progress.configure(value=self.training_total)
                    self.training_status_var.set("Training complete")
                    self._load_model()
                    self.status_var.set("Training completed successfully")
                    self.notebook.select(self.chat_tab)
                    messagebox.showinfo("TinAI", "Training completed. Your updated model is ready to chat.")
                elif kind == "update_status":
                    self.update_status_var.set(str(value))
                elif kind == "update_none":
                    self.update_in_progress = False
                    self.update_button.configure(state="normal")
                    self.update_status_var.set(f"You're up to date | Version {self.app_version}")
                    messagebox.showinfo("TinAI updates", f"You already have the latest version ({self.app_version}).")
                elif kind == "update_ready":
                    self.update_in_progress = False
                    self.update_status_var.set(f"Version {value['version']} downloaded and verified")
                    install = messagebox.askyesno(
                        "TinAI update ready",
                        f"TinAI {value['version']} is ready to install.\n\n"
                        "TinAI will close, replace its program file, and reopen. "
                        "Your local data and model will be preserved. Install now?",
                    )
                    if install:
                        self._launch_update(value)
                    else:
                        self.update_button.configure(state="normal")
                        self.update_status_var.set(f"Update ready to install | Version {value['version']}")
                elif kind == "update_error":
                    self.update_in_progress = False
                    self.update_button.configure(state="normal")
                    self.update_status_var.set("Update check failed")
                    messagebox.showerror("TinAI update", str(value))
                elif kind == "training_error":
                    self.training = False
                    self.train_button.configure(state="normal")
                    self.send_button.configure(state="normal")
                    self.browse_custom_sources_button.configure(state="normal")
                    self.remove_custom_sources_button.configure(state="normal")
                    self.clear_custom_sources_button.configure(state="normal")
                    self.training_status_var.set("Training failed - see log for details")
                    self.status_var.set("Training failed")
                    self._write_training_log(f"\nTRAINING ERROR: {value}\n")
                    messagebox.showerror("TinAI training failed", value)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _write_training_log(self, value: str) -> None:
        self.training_log.configure(state="normal")
        self.training_log.insert("end", value)
        self.training_log.configure(state="disabled")
        self.training_log.see("end")

    def clear_training_log(self) -> None:
        self.training_log.configure(state="normal")
        self.training_log.delete("1.0", "end")
        self.training_log.configure(state="disabled")

    def _enter_pressed(self, _event: tk.Event[Any]) -> str:
        self.send_message()
        return "break"

    def send_message(self) -> None:
        prompt = self.prompt_var.get().strip()
        if not prompt:
            return
        self.prompt_var.set("")
        self._append("You", prompt, "you", save=True)
        if self.training:
            self._append("TinAI", "I am still training. Try again when the training run finishes.", "tinai", save=True)
            return
        if not self.model:
            self._append("TinAI", "I have not been trained yet. Open the Training tab and press Start training.", "tinai", save=True)
            return
        genre = GENRES.get(self.chat_genre_var.get(), "all")
        if genre == "custom_texts" and "custom_texts" not in self.model.get("corpora", {}):
            self._append("TinAI", "No TXT documents have been trained yet. Add .txt files in the Training tab and train again.", "tinai", save=True)
            return
        try:
            max_words = int(self.chat_reply_words_var.get())
            reply = generate_reply(self.model, prompt, genre, max_words=max_words)
        except (KeyError, TypeError, ValueError) as exc:
            self._append("System", f"Generation error: {exc}", "system", save=False)
            return
        if reply is None:
            self.status_var.set("No complete learned reply was found")
            self._append(
                "System",
                "TinAI couldn't find a complete learned sentence connected to that message. "
                "Try adding a more specific topic word or choosing All styles.",
                "system",
                save=False,
            )
            return
        self._append("TinAI", reply, "tinai", save=True)

    def clear_chat(self) -> None:
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", "end")
        self.chat_text.configure(state="disabled")
        self.chat_history = []
        self._persist_chat_history()
        self._append("TinAI", "Conversation cleared. What would you like to say?", "tinai", save=True)

    def export_chat(self) -> None:
        destination = filedialog.asksaveasfilename(
            title="Export TinAI conversation",
            defaultextension=".txt",
            filetypes=(("Text files", "*.txt"), ("JSON files", "*.json")),
            initialfile="TinAI-conversation.txt",
        )
        if not destination:
            return
        path = Path(destination)
        try:
            if path.suffix.lower() == ".json":
                path.write_text(json.dumps(self.chat_history, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                lines = []
                for item in self.chat_history:
                    lines.append(f"{item['speaker']}: {item['text']}")
                    lines.append("")
                path.write_text("\n".join(lines), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc))
        else:
            self.status_var.set(f"Conversation exported to {path.name}")

    def check_for_updates(self) -> None:
        if self.update_in_progress:
            return
        if self.training:
            messagebox.showwarning(
                "Training in progress",
                "Wait for training to finish before installing a TinAI update.",
            )
            return
        if not getattr(sys, "frozen", False) or sys.platform != "win32":
            messagebox.showinfo(
                "TinAI updates",
                "The built-in updater is available in the packaged Windows desktop version.",
            )
            return
        self.update_in_progress = True
        self.update_button.configure(state="disabled")
        self.update_status_var.set("Checking GitHub for updates...")
        threading.Thread(target=self._update_worker, daemon=True).start()

    def _update_worker(self) -> None:
        try:
            release = get_latest_release()
            if not is_newer_version(release["version"], self.app_version):
                self.events.put(("update_none", release["version"]))
                return
            self.events.put(("update_status", f"Downloading TinAI {release['version']}..."))
            downloaded = download_update(release, DATA_ROOT / "updates")
            self.events.put(("update_ready", downloaded))
        except Exception as exc:
            self.events.put(("update_error", str(exc)))

    def _launch_update(self, update: dict[str, str]) -> None:
        if not getattr(sys, "frozen", False) or sys.platform != "win32":
            self.update_button.configure(state="normal")
            messagebox.showerror("TinAI update", "Automatic installation requires the packaged Windows app.")
            return
        updater_path = Path(update["updater"])
        executable_path = Path(update["executable"])
        if not updater_path.is_file() or not executable_path.is_file():
            self.update_button.configure(state="normal")
            messagebox.showerror("TinAI update", "The verified update files could not be found.")
            return
        try:
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [
                    str(updater_path),
                    "--pid", str(os.getpid()),
                    "--target", str(Path(sys.executable).resolve()),
                    "--staged", str(executable_path.resolve()),
                    "--sha256", update["sha256"],
                ],
                cwd=str(DATA_ROOT),
                creationflags=flags,
                close_fds=True,
            )
        except OSError as exc:
            self.update_button.configure(state="normal")
            messagebox.showerror("TinAI update", f"Could not start the installer: {exc}")
            return
        self._persist_chat_history()
        self.destroy()

    def save_settings_from_ui(self) -> None:
        self.settings.update({
            "theme": self.theme_var.get(),
            "default_genre": GENRES.get(self.default_genre_var.get(), "all"),
            "reply_words": int(self.reply_words_var.get()),
            "save_chat_history": bool(self.save_history_var.get()),
            "ask_before_training": bool(self.confirm_training_var.get()),
        })
        try:
            save_settings(self.settings)
        except OSError as exc:
            messagebox.showerror("Settings could not be saved", str(exc))
            return
        self.chat_genre_var.set(self.default_genre_var.get())
        self.chat_reply_words_var.set(str(self.settings["reply_words"]))
        self._apply_theme()
        if not self.settings["save_chat_history"]:
            self.chat_history = []
            try:
                HISTORY_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            self._persist_chat_history()
        self.status_var.set("Settings saved")
        messagebox.showinfo("TinAI settings", "Your settings have been saved.")

    def reset_settings(self) -> None:
        self.settings = dict(DEFAULT_SETTINGS)
        self.theme_var.set(self.settings["theme"])
        self.default_genre_var.set("All styles")
        self.reply_words_var.set(str(self.settings["reply_words"]))
        self.save_history_var.set(self.settings["save_chat_history"])
        self.confirm_training_var.set(self.settings["ask_before_training"])
        self.save_settings_from_ui()

    def _apply_theme(self) -> None:
        self._configure_styles()
        palette = self._palette()
        self.configure(bg=palette["bg"])
        for widget in (self.chat_text, self.training_log, self.model_info_text):
            widget.configure(
                bg=palette["input"],
                fg=palette["input_text"],
                insertbackground=palette["text"],
                highlightbackground=palette["border"],
            )
        self.chat_text.tag_configure("tinai", foreground=palette["accent"])
        self.chat_text.tag_configure("you", foreground=palette["success"])
        self.chat_text.tag_configure("system", foreground=palette["muted"])

    def refresh_model_info(self) -> None:
        if not hasattr(self, "model_info_text"):
            return
        if not self.model:
            self.model_books_var.set("0")
            self.model_words_var.set("0")
            self.model_genres_var.set("0")
            self.model_contexts_var.set("0")
            text = (
                f"Status: {self.model_status_var.get()}\n"
                f"Expected corpus library: {len(self.corpus_descriptions)} corpora / {self.training_total} books\n"
                f"Model file: {MODEL_PATH}\n"
            )
        else:
            summary = self.model.get("summary", {})
            corpora = self.model.get("corpora", {})
            contexts = sum(int(part.get("context_count", 0)) for part in corpora.values())
            retrieval_sentences = sum(
                len(part.get("sentence_index", [])) for part in corpora.values()
            )
            self.model_books_var.set(f"{summary.get('books', 0):,}")
            self.model_words_var.set(f"{summary.get('training_words', 0):,}")
            self.model_genres_var.set(str(summary.get("genres", len(corpora))))
            self.model_contexts_var.set(f"{contexts:,}")
            matching = model_matches_current_library(self.model)
            self.model_status_var.set("Current corpus library" if matching else "Older corpus library")
            source_ids = summary.get("book_ids", [])
            text = (
                f"Model type: {self.model.get('model_type', 'unknown')}\n"
                f"Complete retrieval sentences: {retrieval_sentences:,}\n"
                f"Library status: {self.model_status_var.get()}\n"
                f"Source books recorded in model: {len(source_ids)}\n"
                f"Custom TXT files: {len(summary.get('custom_text_files', []))}\n"
                f"Custom TXT training words: {summary.get('custom_text_training_words', 0):,}\n"
                f"Custom TXT source names: {', '.join(summary.get('custom_text_files', [])) or 'None'}\n"
                f"Current library: {len(self.corpus_descriptions)} corpora / {self.training_total} books\n"
                f"Model file: {MODEL_PATH}\n"
                "\nCorpus breakdown:\n"
            )
            for name, details in corpora.items():
                label = GENRE_LABELS.get(name, name.replace("_", " ").title())
                text += (
                    f"  {label}: {details.get('training_words', 0):,} words, "
                    f"{details.get('context_count', 0):,} contexts\n"
                )
        self.model_info_text.configure(state="normal")
        self.model_info_text.delete("1.0", "end")
        self.model_info_text.insert("1.0", text)
        self.model_info_text.configure(state="disabled")

    def show_model_details(self) -> None:
        self.notebook.select(self.model_tab)
        self.refresh_model_info()

    def open_data_folder(self) -> None:
        try:
            DATA_ROOT.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(str(DATA_ROOT))
            else:
                messagebox.showinfo("TinAI workspace", str(DATA_ROOT))
        except OSError as exc:
            messagebox.showerror("Could not open workspace", str(exc))

    def _on_close(self) -> None:
        if self.training:
            messagebox.showwarning(
                "Training in progress",
                "TinAI is currently training. Wait until training finishes before closing the app.",
            )
            return
        self._persist_chat_history()
        self.destroy()

def main() -> None:
    app = TinAIApp()
    app.mainloop()

if __name__ == "__main__":
    main()
