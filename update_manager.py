"""Secure release checking and downloading for TinAI's Windows updater."""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPOSITORY = "Raaniscool/TinAI"
LATEST_RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
REQUIRED_ASSETS = ("TinAI.exe", "TinAI-Updater.exe")


def version_key(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", str(value).strip())
    if not match:
        raise ValueError(f"Unsupported TinAI version: {value!r}")
    return tuple(int(part) for part in match.groups())


def is_newer_version(latest: str, current: str) -> bool:
    return version_key(latest) > version_key(current)


def current_version(resource_root: Path) -> str:
    version_file = resource_root / "version.txt"
    try:
        value = version_file.read_text(encoding="utf-8").strip()
        version_key(value)
        return value
    except FileNotFoundError:
        return "0.1.0"


def _request(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "TinAI-Desktop-Updater",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def get_latest_release() -> dict[str, Any]:
    try:
        payload = json.loads(_request(LATEST_RELEASE_API).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError("No TinAI update has been published yet.") from exc
        raise RuntimeError(f"GitHub update check failed (HTTP {exc.code}).") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not check for TinAI updates: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("draft") or payload.get("prerelease"):
        raise RuntimeError("GitHub did not return a stable TinAI release.")
    tag = str(payload.get("tag_name", ""))
    version_key(tag)
    found: dict[str, dict[str, str]] = {}
    for asset in payload.get("assets", []):
        if not isinstance(asset, dict):
            continue
        name = asset.get("name")
        digest = asset.get("digest")
        url = asset.get("browser_download_url")
        if name in REQUIRED_ASSETS and isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and isinstance(url, str) and url.startswith("https://github.com/"):
            found[name] = {"url": url, "sha256": digest.split(":", 1)[1]}
    missing = [name for name in REQUIRED_ASSETS if name not in found]
    if missing:
        raise RuntimeError("The latest TinAI release is missing verified update files: " + ", ".join(missing))
    return {"version": tag.lstrip("v"), "tag": tag, "assets": found}


def _download_verified(url: str, destination: Path, expected_sha256: str) -> Path:
    if not url.startswith("https://github.com/"):
        raise RuntimeError("TinAI update download URL was not a trusted GitHub release URL.")
    payload = _request(url)
    actual = hashlib.sha256(payload).hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise RuntimeError(f"SHA-256 verification failed for {destination.name}. The update was not installed.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    return destination


def download_update(release: dict[str, Any], directory: Path) -> dict[str, Any]:
    assets = release["assets"]
    directory.mkdir(parents=True, exist_ok=True)
    executable = _download_verified(
        assets["TinAI.exe"]["url"], directory / "TinAI-new.exe", assets["TinAI.exe"]["sha256"]
    )
    updater = _download_verified(
        assets["TinAI-Updater.exe"]["url"], directory / "TinAI-Updater.exe", assets["TinAI-Updater.exe"]["sha256"]
    )
    return {
        "version": release["version"],
        "executable": str(executable),
        "updater": str(updater),
        "sha256": assets["TinAI.exe"]["sha256"],
    }
