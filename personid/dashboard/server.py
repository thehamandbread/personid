"""Runs the dashboard: picks a free local port, serves it, opens the window, and shuts everything down on Quit."""
from __future__ import annotations

import logging
import secrets
import signal
import socket
import threading
import time
from pathlib import Path

from werkzeug.serving import make_server

from ..config import load_config
from ..settings import SETTINGS_FILE
from .app import Dashboard, Project, create_app
from .window import open_window

log = logging.getLogger(__name__)
DEFAULT_PORT = 8765
LAUNCH_GRACE_S = 120.0        # time for the window to open and make its first request
CLOSE_GRACE_S = 6.0           # after the page says it is closing: a reload re-polls within this and cancels the quit
CRASH_IDLE_S = 300.0          # no word at all (browser killed): minimised pages are throttled to about 1 call a minute


def pick_port(preferred: int = DEFAULT_PORT) -> int:
    for port in (preferred, 0):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return probe.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free local port")


def quit_reason(now: float, started: float, last_ping: float, closing_at: float) -> str | None:
    """Why the dashboard should quit now, or None. Times are time.monotonic() values (0 = never)."""
    heard = last_ping > started
    if closing_at and last_ping < closing_at and now - closing_at > CLOSE_GRACE_S:
        return "the window was closed"
    if (not heard and now - started > LAUNCH_GRACE_S) or (heard and now - last_ping > CRASH_IDLE_S):
        return "the window stopped responding"
    return None


def serve(config_path: Path | None, settings_path: Path | None, port: int = DEFAULT_PORT, window: bool = True) -> int:
    cfg = load_config(config_path if config_path and config_path.exists() else None)
    root = Path.cwd()
    project = Project(root=root, settings_path=settings_path or root / SETTINGS_FILE, people_dir=cfg.people_dir,
                      events_dir=cfg.events_dir, config_path=config_path if config_path and config_path.exists() else None, cfg=cfg)
    port = pick_port(port)
    launch_token = secrets.token_urlsafe(24)
    holder: dict[str, object] = {}
    dash = Dashboard(project, launch_token, on_quit=lambda: threading.Thread(target=holder["server"].shutdown, daemon=True).start())
    app = create_app(dash, {f"127.0.0.1:{port}", f"localhost:{port}"})
    holder["server"] = make_server("127.0.0.1", port, app, threaded=True)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    url = f"http://127.0.0.1:{port}/?t={launch_token}"
    started = time.monotonic()

    def watch() -> None:  # quit when the window is gone, without relying on timers a minimised page may not run
        while True:
            time.sleep(1.0)
            reason = quit_reason(time.monotonic(), started, dash.last_ping, dash.closing_at)
            if reason is None:
                continue
            log.info("quitting: %s", reason)
            dash.quit()
            return

    threading.Thread(target=watch, daemon=True, name="watch").start()
    for sig in (signal.SIGTERM, signal.SIGHUP):  # a plain `kill` or logging out must still stop detection and the window
        signal.signal(sig, signal.default_int_handler)
    if window:  # the address is single-use and only worth showing when no window opens it for us
        print("Person ID dashboard opened in its own window.", flush=True)
    else:
        print(f"Person ID dashboard: {url}", flush=True)
    browser = open_window(url) if window else None
    try:
        holder["server"].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        dash.jobs.cancel()
        dash.stop_engine()
        if browser is not None and browser.poll() is None:
            browser.terminate()
    return 0
