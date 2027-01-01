"""Small helper process that replaces TinAI.exe after the app has exited."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_process_exit(pid: int, timeout_seconds: int = 120) -> None:
    if os.name != "nt":
        raise RuntimeError("The TinAI self-updater currently supports Windows only.")
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    synchronize = 0x00100000
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: the parent process has already exited.
            return
        raise OSError(error, "Could not safely wait for TinAI to close.")
    try:
        result = kernel32.WaitForSingleObject(handle, timeout_seconds * 1000)
        if result != 0:
            raise TimeoutError("TinAI did not close in time. The update was not installed.")
    finally:
        kernel32.CloseHandle(handle)


def apply_update(pid: int, target: Path, staged: Path, expected_sha256: str) -> None:
    if not target.is_absolute() or not staged.is_file() or not target.is_file():
        raise RuntimeError("The update files or installation path are invalid.")
    if sha256_file(staged).lower() != expected_sha256.lower():
        raise RuntimeError("The downloaded TinAI executable failed its SHA-256 check.")
    wait_for_process_exit(pid)

    backup = target.with_name(target.name + ".previous")
    replacement = target.with_name(target.name + ".new")
    replacement.write_bytes(staged.read_bytes())
    if sha256_file(replacement).lower() != expected_sha256.lower():
        replacement.unlink(missing_ok=True)
        raise RuntimeError("The staged update changed during installation.")
    try:
        if backup.exists():
            backup.unlink()
        os.replace(target, backup)
        os.replace(replacement, target)
        subprocess.Popen([str(target)], cwd=str(target.parent), close_fds=True)
    except Exception:
        if backup.exists():
            try:
                target.unlink(missing_ok=True)
                os.replace(backup, target)
            except OSError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Install a verified TinAI desktop update.")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        apply_update(args.pid, args.target.resolve(), args.staged.resolve(), args.sha256)
    except Exception as exc:
        # The helper is a console executable so an installation failure is visible.
        print(f"TinAI update failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
