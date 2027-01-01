"""TinAI desktop application. Launch this module through tinai_gui.exe on Windows."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable

from tinai import generate_reply
from train import BOOK_LIMIT, load_manifest, train_model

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
    "Historical narrative": "historical_narrative"
}

def resource_root() -> Path:
    """Read bundled manifest from PyInstaller's extraction folder when frozen."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent

def user_data_root() -> Path:
    """Keep downloads and model files in a writable per-user directory."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TinAI"
    return Path.home() / ".tinai"

RESOURCE_ROOT = resource_root()
DATA_ROOT = user_data_root()
MODEL_PATH = DATA_ROOT / "models" / "tinai_model.json"

def expected_book_ids() -> list[int]:
    manifest = load_manifest(RESOURCE_ROOT)
    return sorted(
        int(book["id"])
        for details in manifest.values()
        for book in details["books"]
    )

def model_matches_current_library(model: dict[str, Any]) -> bool:
    saved_ids = model.get("summary", {}).get("book_ids", [])
    return saved_ids == expected_book_ids()

def load_saved_model() -> dict[str, Any] | None:
    if not MODEL_PATH.is_file():
        return None
    with MODEL_PATH.open("r", encoding="utf-8") as handle:
        model = json.load(handle)
    if model.get("format_version") != 1 or not model.get("corpora"):
        raise ValueError("The saved model is invalid. Train TinAI again.")
    return model

class QueueWriter:
    """Redirect background training output into the GUI event queue."""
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
        self.geometry("980x700")
        self.minsize(760, 540)
        self.configure(bg="#101722")

        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.model: dict[str, Any] | None = None
        self.training = False
        self.genre_name = tk.StringVar(value="All styles")
        self.status = tk.StringVar(value="Checking for a saved model...")
        self.log_window: tk.Toplevel | None = None
        self.log_text: tk.Text | None = None

        self._style()
        self._layout()
        self._load_model()
        self.after(100, self._poll_events)

    def _style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#101722")
        style.configure("Panel.TFrame", background="#1a2636")
        style.configure("TLabel", background="#101722", foreground="#e9eff8", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 26, "bold"), foreground="#f4f7fb")
        style.configure("Muted.TLabel", foreground="#9eacc0")
        style.configure("PanelTitle.TLabel", background="#1a2636", foreground="#f4f7fb", font=("Segoe UI", 12, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("Accent.TButton", background="#5b8def", foreground="#ffffff", font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#477bdc"), ("disabled", "#3b4a60")])
        style.configure("Horizontal.TProgressbar", troughcolor="#263549", background="#5b8def")

    def _layout(self) -> None:
        outer = ttk.Frame(self, padding=20)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 16))
        title_box = ttk.Frame(header)
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(title_box, text="TIN AI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            title_box,
            text="A language-learning experiment trained on human-written English",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(header, textvariable=self.status, style="Muted.TLabel", wraplength=270).pack(side="right")

        controls = ttk.Frame(outer, style="Panel.TFrame", padding=14)
        controls.pack(fill="x", pady=(0, 12))
        model_info = ttk.Frame(controls, style="Panel.TFrame")
        model_info.pack(side="left", fill="x", expand=True)
        ttk.Label(model_info, text="YOUR MODEL", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            model_info,
            text="Train once, then chat without an internet connection.",
            background="#1a2636",
            foreground="#aebbd0",
        ).pack(anchor="w", pady=(4, 0))
        actions = ttk.Frame(controls, style="Panel.TFrame")
        actions.pack(side="right")
        self.train_button = ttk.Button(actions, text="Train TinAI", style="Accent.TButton", command=self.start_training)
        self.train_button.pack(side="left", padx=(0, 8))
        self.details_button = ttk.Button(actions, text="Model details", command=self.show_details)
        self.details_button.pack(side="left")

        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 12))

        panel = ttk.Frame(outer, style="Panel.TFrame", padding=14)
        panel.pack(fill="both", expand=True)
        chat_header = ttk.Frame(panel, style="Panel.TFrame")
        chat_header.pack(fill="x", pady=(0, 10))
        ttk.Label(chat_header, text="Conversation", style="PanelTitle.TLabel").pack(side="left")
        ttk.Label(chat_header, text="Writing style", background="#1a2636", foreground="#aebbd0").pack(side="right", padx=(0, 8))
        self.genre_picker = ttk.Combobox(
            chat_header,
            textvariable=self.genre_name,
            values=list(GENRES.keys()),
            state="readonly",
            width=32,
        )
        self.genre_picker.pack(side="right")

        chat_body = ttk.Frame(panel, style="Panel.TFrame")
        chat_body.pack(fill="both", expand=True)
        self.chat = tk.Text(
            chat_body,
            wrap="word",
            state="disabled",
            bg="#111b29",
            fg="#e8eef7",
            insertbackground="#ffffff",
            relief="flat",
            padx=15,
            pady=13,
            font=("Segoe UI", 11),
            spacing3=9,
        )
        scroll = ttk.Scrollbar(chat_body, orient="vertical", command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set)
        self.chat.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.chat.tag_configure("tinai", foreground="#a9c7ff", font=("Segoe UI", 11, "bold"))
        self.chat.tag_configure("you", foreground="#8ee0bd", font=("Segoe UI", 11, "bold"))
        self.chat.tag_configure("system", foreground="#9eacc0", font=("Segoe UI", 9, "italic"))
        self._append("TinAI", "Hello. Train me on the text collections, then send me a message.", "tinai")

        input_row = ttk.Frame(panel, style="Panel.TFrame")
        input_row.pack(fill="x", pady=(11, 0))
        self.prompt = tk.StringVar()
        self.entry = ttk.Entry(input_row, textvariable=self.prompt, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=7)
        self.entry.bind("<Return>", self._enter_pressed)
        self.send_button = ttk.Button(input_row, text="Send", style="Accent.TButton", command=self.send_message)
        self.send_button.pack(side="left", padx=(8, 0))

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))
        ttk.Label(footer, text=f"Local files: {DATA_ROOT}", style="Muted.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Training log", command=self.open_log).pack(side="right", padx=(8, 0))
        ttk.Button(footer, text="Clear chat", command=self.clear_chat).pack(side="right")

    def _append(self, speaker: str, text: str, tag: str) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", speaker + "\n", tag)
        self.chat.insert("end", text + "\n\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _load_model(self) -> None:
        try:
            self.model = load_saved_model()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.model = None
            self.status.set("Saved model could not be loaded")
            self._append("System", str(exc), "system")
            return
        if self.model:
            summary = self.model.get("summary", {})
            if model_matches_current_library(self.model):
                self.status.set(
                    f"Ready | {summary.get('books', 0)} books | "
                    f"{summary.get('training_words', 0):,} words"
                )
                self._append("System", "Your trained model was loaded. Chat is ready.", "system")
            else:
                current_count = len(expected_book_ids())
                self.status.set(f"Update available | {current_count} source books")
                self._append(
                    "System",
                    "Your saved model was trained with an earlier corpus library. "
                    "Press Train TinAI to learn from the expanded collection. "
                    "You can still chat with the older model until then.",
                    "system",
                )
        else:
            self.status.set("Not trained yet | Press Train TinAI to begin")

    def start_training(self) -> None:
        if self.training:
            return
        manifest = load_manifest(RESOURCE_ROOT)
        source_count = sum(len(details["books"]) for details in manifest.values())
        corpus_count = len(manifest)
        start = messagebox.askyesno(
            "Train TinAI",
            f"TinAI will download {source_count} human-authored source books across "
            f"{corpus_count} distinct corpora and train locally. Each book is capped "
            f"at {BOOK_LIMIT:,} training words to balance the collection. "
            "The first training run requires internet access. Continue?",
        )
        if not start:
            return

        self.training = True
        self.train_button.configure(state="disabled")
        self.details_button.configure(state="disabled")
        self.send_button.configure(state="disabled")
        self.progress.start(12)
        self.status.set("Downloading text and training...")
        self._append("System", "Training started. Open Training log to watch progress.", "system")
        self.open_log()
        threading.Thread(target=self._training_worker, daemon=True).start()

    def _training_worker(self) -> None:
        try:
            DATA_ROOT.mkdir(parents=True, exist_ok=True)
            import contextlib
            writer = QueueWriter(lambda part: self.events.put(("log", part)))
            with contextlib.redirect_stdout(writer):
                path = train_model(RESOURCE_ROOT, data_root=DATA_ROOT)
            self.events.put(("training_done", str(path)))
        except Exception as exc:
            self.events.put(("training_error", str(exc)))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self._write_log(value)
                elif kind == "training_done":
                    self.training = False
                    self.progress.stop()
                    self.train_button.configure(state="normal")
                    self.details_button.configure(state="normal")
                    self.send_button.configure(state="normal")
                    try:
                        self.model = load_saved_model()
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        self.model = None
                        self.status.set("Model could not be reloaded")
                        messagebox.showerror("TinAI", str(exc))
                    else:
                        summary = (self.model or {}).get("summary", {})
                        books = summary.get("books", 0)
                        words = summary.get("training_words", 0)
                        self.status.set(f"Ready | {books} books | {words:,} words")
                        self._append(
                            "TinAI",
                            f"I finished training on {books} books and {words:,} words. "
                            "You can talk with me now.",
                            "tinai",
                        )
                        messagebox.showinfo("TinAI", "Training completed successfully.")
                elif kind == "training_error":
                    self.training = False
                    self.progress.stop()
                    self.train_button.configure(state="normal")
                    self.details_button.configure(state="normal")
                    self.send_button.configure(state="normal")
                    self.status.set("Training failed")
                    self._append("System", f"Training failed: {value}", "system")
                    messagebox.showerror("Training failed", value)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def open_log(self) -> None:
        if self.log_window is None or not self.log_window.winfo_exists():
            self.log_window = tk.Toplevel(self)
            self.log_window.title("TinAI training log")
            self.log_window.geometry("720x400")
            self.log_text = tk.Text(
                self.log_window,
                bg="#111b29",
                fg="#dce6f2",
                insertbackground="#ffffff",
                relief="flat",
                padx=12,
                pady=10,
                font=("Consolas", 9),
            )
            self.log_text.pack(fill="both", expand=True)
        self.log_window.lift()

    def _write_log(self, value: str) -> None:
        self.open_log()
        if self.log_text is not None:
            self.log_text.insert("end", value)
            self.log_text.see("end")

    def _enter_pressed(self, _event: tk.Event[Any]) -> str:
        self.send_message()
        return "break"

    def send_message(self) -> None:
        prompt = self.prompt.get().strip()
        if not prompt:
            return
        self.prompt.set("")
        self._append("You", prompt, "you")
        if self.training:
            self._append("TinAI", "I am still learning from the texts. Try again when training finishes.", "tinai")
            return
        if not self.model:
            self._append("TinAI", "I have not been trained yet. Press Train TinAI first.", "tinai")
            return
        genre = GENRES.get(self.genre_name.get(), "all")
        try:
            reply = generate_reply(self.model, prompt, genre)
        except (KeyError, TypeError, ValueError) as exc:
            reply = f"I had trouble generating a reply: {exc}"
        self._append("TinAI", reply, "tinai")

    def show_details(self) -> None:
        if not self.model:
            messagebox.showinfo("TinAI model", "No trained model is saved yet.")
            return
        summary = self.model.get("summary", {})
        lines = [
            f"Books: {summary.get('books', 0)}",
            f"Training words: {summary.get('training_words', 0):,}",
            f"Genres: {summary.get('genres', len(self.model.get('corpora', {})))}",
            f"Matches current corpus library: {'Yes' if model_matches_current_library(self.model) else 'No, retraining recommended'}",
            "",
        ]
        for name, data in self.model.get("corpora", {}).items():
            lines.append(
                f"{name}: {data.get('training_words', 0):,} words | "
                f"{data.get('context_count', 0):,} contexts"
            )
        lines.extend(["", f"Saved model: {MODEL_PATH}"])
        messagebox.showinfo("TinAI model details", "\n".join(lines))

    def clear_chat(self) -> None:
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self._append("TinAI", "Conversation cleared. What would you like to say?", "tinai")

def main() -> None:
    TinAIApp().mainloop()

if __name__ == "__main__":
    main()
