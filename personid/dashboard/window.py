"""Opens the dashboard in its own Chrome app window (no address bar or tabs). A dedicated profile folder makes it a
separate browser process that we own and can close on Quit; without Chrome/Chromium it falls back to the default browser."""
from __future__ import annotations

import shutil
import subprocess
import webbrowser
from pathlib import Path

BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def find_browser() -> str | None:
    return next((path for name in BROWSERS if (path := shutil.which(name))), None)


def open_window(url: str, profile: Path | None = None) -> subprocess.Popen | None:
    """Returns the browser process when we own it (so Quit can close it), else None."""
    browser = find_browser()
    if browser is None:
        webbrowser.open(url)
        return None
    profile = profile or Path.home() / ".cache" / "personid" / "chrome-profile"
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
         "--window-size=1180,830", "--disable-features=Translate"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
