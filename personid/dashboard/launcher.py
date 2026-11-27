"""`personid install-launcher`: a user-level desktop entry so Person ID opens from the applications menu (no sudo)."""
from __future__ import annotations

import sys
from pathlib import Path

ICON = Path(__file__).parent / "static" / "icons" / "personid.svg"


def _quote(value: str) -> str:
    """Desktop Entry Exec quoting: double-quote anything with spaces, escape the characters the spec reserves."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$").replace("%", "%%")
    return f'"{escaped}"' if any(c in value for c in " \t\"'\\><~|&;$*?#()`") else escaped


def desktop_entry(project: Path, config: Path | None, python: str = sys.executable, icon: Path = ICON) -> str:
    exec_line = " ".join([_quote(python), "-m", "personid", *(["-c", _quote(str(config))] if config else []), "dashboard"])
    return ("[Desktop Entry]\nType=Application\nName=Person ID\nComment=Face and body recognition dashboard\n"
            f"Exec={exec_line}\nPath={project}\nIcon={icon}\nTerminal=false\nCategories=Utility;\nStartupWMClass=Person ID\n")


def install_launcher(project: Path, config: Path | None) -> Path:
    target = Path.home() / ".local" / "share" / "applications" / "personid.desktop"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(desktop_entry(project.resolve(), config.resolve() if config else None), encoding="utf-8")
    target.chmod(0o755)
    return target
