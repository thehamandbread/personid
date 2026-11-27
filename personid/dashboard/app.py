"""The dashboard server: a small Flask app on 127.0.0.1 that edits files and settings and runs the personid commands
as subprocesses. Detection's video is the engine's own native window; the only video here is the camera preview,
which runs while detection is stopped and lets go of the camera before detection starts."""
from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from flask import Flask, Response, abort, jsonify, make_response, redirect, request, send_from_directory

from ..cameras import cameras_json
from ..config import Config
from ..enroll import remove_person
from ..identity import list_people
from ..presence import PRESENCE_FILE, STALE_AFTER_S
from ..session import clean_name, list_sessions, update_session
from ..settings import Settings, SettingsError, apply_settings, enabled_set, load_settings, save_settings
from .media import (delete_media, list_media, media_file, people_summary, person_path, read_check_cache, save_upload,
                    thumbnail, write_check_cache)
from .processes import Busy, JobRunner, Managed, Step

log = logging.getLogger(__name__)
COOKIE = "personid_dashboard"
MAX_FILES_PER_UPLOAD = 50
MAX_UPLOAD_BYTES = 8 * 1024**3


@dataclass
class Project:
    root: Path
    settings_path: Path
    people_dir: Path
    events_dir: Path
    config_path: Path | None = None
    cfg: Config | None = None                                 # config.toml values, so the page can show the camera in use
    launcher: Callable[[list[str]], list[str]] | None = None  # tests replace this with a fake command

    def command(self, args: list[str]) -> list[str]:
        if self.launcher is not None:
            return self.launcher(args)
        cmd = [sys.executable, "-m", "personid"]
        if self.config_path is not None:
            cmd += ["-c", str(self.config_path)]
        return cmd + ["--settings", str(self.settings_path), *args]


class EngineFailed(RuntimeError):
    pass


class Dashboard:
    """All the state the routes share: the engine process, the job runner, settings access, the quit signal."""

    def __init__(self, project: Project, launch_token: str, on_quit: Callable[[], None],
                 verify_peer: Callable[[dict], bool] | None = None) -> None:
        # `launch_token` travels in the address handed to the browser (visible in `ps`), so it works exactly once: it is
        # swapped for `token`, a separate session secret that only ever lives in the cookie.
        self.project, self.on_quit = project, on_quit
        self.verify_peer = verify_peer or same_user_peer  # tests inject a stand-in; the real server checks /proc/net/tcp
        self.launch_token: str | None = launch_token
        self.token = secrets.token_urlsafe(24)
        self._token_lock = threading.Lock()
        self.engine: Managed | None = None
        self.engine_started = 0.0
        self.jobs = JobRunner(project.root, on_done=self._after_job)
        self.last_ping = time.monotonic()
        self.closing_at = 0.0  # when the page last said it was closing (see server.watch)
        self._lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self._quitting = False
        self._preview_lock = threading.Lock()
        self._preview_gen = 0                      # bumped to tell the running preview to let go of the camera
        self._preview_idle = threading.Event()     # set while no preview holds the camera
        self._preview_idle.set()

    # ---- camera preview (one at a time; the camera can only be opened by one program)
    def claim_preview(self) -> int:
        with self._preview_lock:
            self._preview_gen += 1
            self._preview_idle.wait(3.0)  # the previous preview (another tab, a camera switch) closes the camera first
            self._preview_idle.clear()
            return self._preview_gen

    def preview_wanted(self, gen: int) -> bool:
        return gen == self._preview_gen and not self.engine_running() and not self._quitting

    def release_preview(self) -> None:
        self._preview_idle.set()

    def stop_preview(self) -> None:
        self._preview_gen += 1
        self._preview_idle.wait(3.0)

    # ---- settings
    def settings(self) -> Settings:
        return load_settings(self.project.settings_path)

    def edit_settings(self, change: Callable[[Settings], Settings]) -> Settings:
        """Read, change and write the settings as ONE step under a lock: a finishing job, two quick clicks and a camera
        change must never overwrite each other with values computed from a stale read."""
        with self._settings_lock:
            new = change(self.settings())
            save_settings(self.project.settings_path, new)
            return new

    def bump_refresh(self, name: str) -> None:
        """Tell a running engine that `name`'s photo files changed (it reloads just that person)."""
        self.edit_settings(lambda s: replace(s, refresh={**s.refresh, name: s.refresh.get(name, 0) + 1}))

    # ---- engine
    def engine_running(self) -> bool:
        return self.engine is not None and self.engine.running

    def start_engine(self, session_name: str = "") -> None:
        with self._lock:
            if self.engine_running():
                raise Busy("detection is already running")
            self.stop_preview()  # the camera can only be open in one program
            name = clean_name(session_name)
            self.engine = Managed(self.project.command(["run", *([f"--session={name}"] if name else [])]), self.project.root).start()
            self.engine_started = time.time()
            deadline = time.monotonic() + 2.5  # a bad camera or config makes the engine exit almost at once: say why
            while time.monotonic() < deadline and self.engine.running:
                time.sleep(0.1)
            if not self.engine.running:
                tail = [ln for ln in self.engine.lines if ln.strip() and "Warning" not in ln][-3:]
                raise EngineFailed("detection did not start: " + (" | ".join(tail) or f"exit code {self.engine.exit_code}"))

    def stop_engine(self) -> None:
        with self._lock:
            if self.engine is not None:
                self.engine.stop(grace=10.0)

    def engine_status(self) -> dict[str, Any]:
        running = self.engine_running()
        return {"running": running, "since": self.engine_started if running else 0,
                "exit_code": None if self.engine is None else self.engine.exit_code,
                "log": [] if self.engine is None else [ln for ln in list(self.engine.lines)[-40:] if "FutureWarning" not in ln
                                                       and "tform.estimate" not in ln]}

    # ---- jobs
    def _after_job(self, job: Any) -> None:
        """Remember each photo check next to the photos (badges in the UI), and make a running engine reload them."""
        touched = {s.person for s in job.steps if s.person}
        for result in job.results:
            check = result.get("check") if "check" in result else result
            if check and "photos" in check and check.get("person"):
                try:
                    write_check_cache(person_path(self.project.people_dir, check["person"]), check)
                except ValueError:
                    continue
        for name in touched if (job.state == "done" or job.results) else ():
            try:
                self.bump_refresh(name)
            except (SettingsError, OSError) as exc:
                log.warning("could not signal the engine to reload %s's photos: %s", name, exc)

    # ---- quit
    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self._preview_gen += 1
        self.jobs.cancel()
        self.stop_engine()
        self.on_quit()


def same_user_peer(environ: dict, tcp_path: str = "/proc/net/tcp", uid: int | None = None) -> bool:
    """True when the program on the other end of this loopback connection runs as OUR user. Linux lists every TCP
    socket with its owner in /proc/net/tcp; we find the client's socket by its port. Fails closed (False) if the
    ports are missing or the table cannot be read. Used where the launch secret is exchanged, so another account on
    the machine that reads the secret from the process list still cannot use it."""
    uid = os.getuid() if uid is None else uid
    try:
        client_port, server_port = int(environ["REMOTE_PORT"]), int(environ["SERVER_PORT"])
        with open(tcp_path, encoding="ascii") as table:
            rows = table.read().splitlines()[1:]
    except (KeyError, ValueError, OSError):
        return False
    local, remote = f"0100007F:{client_port:04X}", f"0100007F:{server_port:04X}"  # 127.0.0.1, little-endian hex
    for row in rows:
        fields = row.split()
        if len(fields) > 7 and fields[1] == local and fields[2] == remote:
            return int(fields[7]) == uid
    return False


def same(a: str, b: str) -> bool:
    """Constant-time string comparison that also accepts non-ASCII input (hmac.compare_digest raises on it for str)."""
    return hmac.compare_digest(a.encode("utf-8", "replace"), b.encode("utf-8", "replace"))


def _tail_events(path: Path, count: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 64 * 1024))
        lines = handle.read().decode("utf-8", "replace").splitlines()
    events = []
    for line in lines[-count:]:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def _session_events(path: Path, session_id: str, count: int) -> list[dict[str, Any]]:
    """The last `count` events of one session ("none": events from before sessions existed). shortcut: reads the whole log; fine for months of arrivals, switch to
    per-session files if events.jsonl grows past tens of MB."""
    if not path.is_file():
        return []
    events = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if session_id != "none" and f'"{session_id}"' not in line:  # cheap pre-filter before parsing
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("session", "none") == session_id:
                events.append(event)
    return events[-count:]


def _presence(events_dir: Path) -> dict[str, Any]:
    try:
        data = json.loads((events_dir / PRESENCE_FILE).read_text(encoding="utf-8"))
        import datetime as dt
        age = (dt.datetime.now().astimezone() - dt.datetime.fromisoformat(data["updated"])).total_seconds()
        updated = dt.datetime.fromisoformat(data["updated"]).timestamp()
    except (OSError, ValueError, KeyError):
        return {"running": False, "stale": True, "here": [], "updated": 0}
    stale = (not data.get("running")) or age > STALE_AFTER_S
    return {"running": bool(data.get("running")) and not stale, "stale": stale, "here": [] if stale else data.get("here", []),
            "updated": updated}


def create_app(dash: Dashboard, allowed_hosts: set[str]) -> Flask:
    app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    allowed_origins = {f"http://{h}" for h in allowed_hosts}
    project = dash.project

    def fail(message: str, status: int = 400) -> tuple[Response, int]:
        return jsonify(error=message), status

    @app.before_request
    def guard() -> Any:
        # Only our own page may drive this server: right Host (blocks DNS rebinding), right Origin on writes (blocks
        # other websites posting to localhost), and the per-launch secret cookie (blocks everything else).
        if request.host.lower() not in allowed_hosts:
            abort(403)
        if request.method not in ("GET", "HEAD") and request.headers.get("Origin", "") not in allowed_origins | {""}:
            abort(403)
        if request.path == "/" and request.args.get("t"):
            with dash._token_lock:  # one use only: after the page has its cookie, the address is worthless
                # the peer check comes first and a refusal does NOT spend the token, so another account that read the
                # secret from the process list can neither use it nor lock our own window out
                accepted = (dash.launch_token is not None and same(request.args["t"], dash.launch_token)
                            and dash.verify_peer(request.environ))
                if accepted:
                    dash.launch_token = None
            if accepted:
                response = make_response(redirect("/"))
                response.set_cookie(COOKIE, dash.token, httponly=True, samesite="Strict", path="/")
                return response
        if not same(request.cookies.get(COOKIE, ""), dash.token):
            abort(403)
        return None

    @app.after_request
    def harden(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"  # an uploaded file is never treated as a web page
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
                                                       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(403)
    def forbidden(_: Any) -> tuple[Response, int]:
        return fail("forbidden: open the dashboard from its launcher", 403)

    @app.errorhandler(404)
    def not_found(_: Any) -> tuple[Response, int]:
        return fail("not found", 404)

    @app.errorhandler(413)
    def too_big(_: Any) -> tuple[Response, int]:
        return fail("that upload is too large", 413)

    @app.errorhandler(SettingsError)
    def bad_settings(exc: SettingsError) -> tuple[Response, int]:
        return fail(f"settings problem: {exc}", 500)

    @app.get("/")
    def index() -> Response:
        return send_from_directory(app.static_folder, "index.html")

    # ---- state
    @app.get("/api/state")
    def state() -> Response:
        dash.last_ping = time.monotonic()  # the page polls this every second, so it doubles as "the window is still open"
        try:
            settings, settings_error = dash.settings(), ""
        except SettingsError as exc:  # hand-edited or half-written file: show the problem and use the defaults
            settings, settings_error = Settings(), str(exc)
        names = list_people(project.people_dir)
        enabled = enabled_set(settings, names)
        cam = apply_settings(project.cfg or Config(), settings).camera  # config.toml with the dashboard's choice on top
        here, engine = _presence(project.events_dir), dash.engine_status()
        # "ready" = the engine has processed a frame (it writes presence on its first frame), not just been spawned:
        # loading the models and opening the camera takes several seconds, which the page shows as "Starting"
        engine["ready"] = engine["running"] and here["running"] and here["updated"] >= engine["since"] - 1
        return jsonify(engine=engine, job=None if dash.jobs.job is None else dash.jobs.job.to_dict(),
                       camera={"device": cam.device, "index": cam.index, "width": cam.width, "height": cam.height},
                       people=people_summary(project.people_dir, enabled),
                       here=here, settings_error=settings_error)

    @app.post("/api/closed")
    def closed() -> Response:
        dash.closing_at = time.monotonic()  # sent by the page as it unloads; the watcher quits unless the page comes back
        return jsonify(ok=True)

    @app.get("/api/events")
    def events() -> Response:
        count, session_id = min(500, request.args.get("n", 40, type=int)), request.args.get("session", "")
        path = project.events_dir / "events.jsonl"
        return jsonify(events=_session_events(path, session_id, count) if session_id else _tail_events(path, count))

    @app.get("/api/sessions")
    def sessions() -> Response:
        return jsonify(sessions=list_sessions(project.events_dir), retention_days=(project.cfg or Config()).notify.retention_days)

    @app.post("/api/sessions/<session_id>")
    def edit_session(session_id: str) -> Any:
        body = request.get_json(silent=True) or {}
        name, keep = body.get("name"), body.get("keep")
        if (name is not None and not isinstance(name, str)) or (keep is not None and not isinstance(keep, bool)):
            return fail("name must be text and keep true or false")
        try:
            return jsonify(session=update_session(project.events_dir, session_id, name, keep))
        except (FileNotFoundError, ValueError) as exc:
            return fail("no such session", 404) if isinstance(exc, FileNotFoundError) else fail(str(exc))

    @app.get("/api/snapshots/<filename>")
    def snapshot_file(filename: str) -> Any:
        if not filename.endswith(".jpg"):
            return fail("not found", 404)
        return send_from_directory(project.events_dir / "snapshots", filename)  # refuses paths outside that folder

    # ---- engine
    @app.post("/api/engine/start")
    def engine_start() -> Any:
        try:
            dash.start_engine(str((request.get_json(silent=True) or {}).get("session", "")))
        except Busy as exc:
            return fail(str(exc), 409)
        except EngineFailed as exc:
            return fail(str(exc), 500)
        return jsonify(ok=True)

    @app.post("/api/engine/stop")
    def engine_stop() -> Response:
        dash.stop_engine()
        return jsonify(ok=True)

    @app.post("/api/quit")
    def quit_app() -> Response:
        threading.Thread(target=dash.quit, daemon=True, name="quit").start()
        return jsonify(ok=True)

    # ---- camera
    @app.get("/api/cameras")
    def cameras() -> Any:
        if request.args.get("probe") != "1":
            return jsonify(cameras=cameras_json(False))
        if dash.engine_running():
            return fail("Stop detection first: the camera is in use", 409)
        dash.stop_preview()  # the probe opens every camera, including the one the preview may still hold
        try:
            done = subprocess.run(project.command(["cameras", "--probe", "--json"]), cwd=project.root, capture_output=True,
                                  text=True, timeout=120)
            return jsonify(cameras=json.loads(done.stdout))
        except (subprocess.TimeoutExpired, ValueError) as exc:
            return fail(f"scanning the cameras failed: {exc}", 500)

    @app.post("/api/camera")
    def set_camera() -> Any:
        if dash.engine_running():
            return fail("Stop detection first to change the camera", 409)
        body = request.get_json(silent=True) or {}
        select = body.get("select")
        if not isinstance(select, dict) or not (set(select) <= {"device", "index"} and select):
            return fail("choose a camera")
        camera = {**select, **{k: body[k] for k in ("width", "height") if k in body}}
        try:
            dash.edit_settings(lambda s: replace(s, camera=camera))
        except SettingsError as exc:
            return fail(str(exc))
        return jsonify(ok=True, camera=camera)

    @app.get("/api/camera/live")
    def camera_live() -> Any:
        """The selected camera as a live MJPEG stream (an <img> shows it). Ends when the page lets go, another preview
        starts, or detection starts."""
        if dash.engine_running():
            return fail("Stop detection first: the camera is in use", 409)
        import cv2
        from ..capture import LatestFrameCapture
        cam = apply_settings(project.cfg or Config(), dash.settings()).camera
        gen = dash.claim_preview()
        try:
            cap = LatestFrameCapture.from_config(cam).start()
        except (RuntimeError, cv2.error) as exc:
            dash.release_preview()
            return fail(f"cannot open the camera: {exc}", 502)

        def frames() -> Any:
            while dash.preview_wanted(gen):
                frame = cap.read(timeout=2.0)
                if frame is None:
                    if cap.error:
                        return
                    continue
                scale = min(1.0, 960 / frame.shape[1])  # the preview only needs to show which camera is which
                if scale < 1.0:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(1 / 15)

        response = Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
        released = threading.Lock()

        def close() -> None:  # runs when the stream ends for ANY reason, even if it never started
            if released.acquire(blocking=False):
                cap.stop()
                dash.release_preview()
        response.call_on_close(close)
        return response

    # ---- people
    @app.post("/api/people")
    def add_person() -> Any:
        name = str((request.get_json(silent=True) or {}).get("name", "")).strip()
        try:
            path = person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        if path.exists():
            return fail(f"{name} already exists", 409)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.mkdir(mode=0o700)
        # a new person is looked for from the start (when the settings hold an explicit list)
        dash.edit_settings(lambda s: s if s.enabled is None else replace(s, enabled=sorted({*s.enabled, name})))
        return jsonify(ok=True)

    @app.post("/api/people/<name>/enabled")
    def toggle_person(name: str) -> Any:
        try:
            person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        want = bool((request.get_json(silent=True) or {}).get("enabled"))

        def change(settings: Settings) -> Settings:
            current = enabled_set(settings, list_people(project.people_dir))
            return replace(settings, enabled=sorted((current | {name}) if want else (current - {name})))
        dash.edit_settings(change)
        return jsonify(ok=True)

    @app.delete("/api/people/<name>")
    def delete_person(name: str) -> Any:
        try:
            person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        if name in dash.jobs.busy_with():
            return fail(f"{name} is being processed right now; wait for the job to finish", 409)
        remove_person(Config(people_dir=project.people_dir, events_dir=project.events_dir), name, confirmed=True)
        dash.edit_settings(lambda s: s if s.enabled is None else replace(s, enabled=[n for n in s.enabled if n != name]))
        return jsonify(ok=True)

    @app.get("/api/people/<name>/files")
    def person_files(name: str) -> Any:
        try:
            path = person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        if not path.is_dir():
            return fail("no such person", 404)
        check = read_check_cache(path)
        return jsonify(**list_media(path), check={k: check[k] for k in ("accepted", "total", "weak", "healthy") if k in check})

    @app.get("/api/people/<name>/<kind>/<filename>")
    def person_file(name: str, kind: str, filename: str) -> Any:
        try:
            path = person_path(project.people_dir, name)
            if request.args.get("thumb") == "1" and kind == "photo":
                return Response(thumbnail(path, filename), mimetype="image/jpeg", headers={"Cache-Control": "max-age=60"})
            return send_from_directory(media_file(path, kind, filename).parent, filename)
        except (ValueError, FileNotFoundError):
            return fail("not found", 404)

    @app.delete("/api/people/<name>/<kind>/<filename>")
    def delete_file(name: str, kind: str, filename: str) -> Any:
        try:
            delete_media(person_path(project.people_dir, name), kind, filename)
        except (ValueError, FileNotFoundError):
            return fail("not found", 404)
        dash.bump_refresh(name)
        return jsonify(ok=True)

    # ---- uploads and processing jobs
    def start_job(label: str, steps: list[Step]) -> tuple[dict[str, Any], int]:
        try:
            job = dash.jobs.submit(label, steps)
        except Busy as exc:
            return {"error": str(exc)}, 409
        return {"ok": True, "job": job.to_dict()}, 200

    @app.post("/api/people/<name>/upload")
    def upload(name: str) -> Any:
        try:
            path = person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        if not path.is_dir():
            return fail("no such person: add them first", 404)
        files = request.files.getlist("files")
        if not files or len(files) > MAX_FILES_PER_UPLOAD:
            return fail(f"send between 1 and {MAX_FILES_PER_UPLOAD} files")
        if dash.jobs.busy_with():
            return fail("another job is still running", 409)
        saved = [save_upload(f, path) for f in files]
        photos = [s for s in saved if s["kind"] == "photo"]
        videos = [s for s in saved if s["kind"] == "video"]
        skipped = [{"file": s["original"], "note": s["note"]} for s in saved if s["kind"] == "skipped"]
        if not photos and not videos:
            return jsonify(error="none of those files could be used", skipped=skipped), 400
        delete_video = request.form.get("delete_video") == "1"
        steps = [Step(f"Extract photos from {Path(v['path']).name}", project.command(
            ["add-video", name, str(v["path"]), "--json", *(["--delete-video"] if delete_video else [])]), name) for v in videos]
        if not videos:  # add-video checks the whole folder itself at the end, so a separate check is only for photos
            steps = [Step(f"Check {len(photos)} photo(s)", project.command(["check", name, "--json"]), name)]
        payload, status = start_job(f"Add media for {name}", steps)
        payload.update(skipped=skipped, saved={"photos": len(photos), "videos": len(videos)})
        return jsonify(payload), status

    @app.post("/api/people/<name>/process")
    def process_stored(name: str) -> Any:
        try:
            path = person_path(project.people_dir, name)
        except ValueError as exc:
            return fail(str(exc))
        body = request.get_json(silent=True) or {}
        steps = []
        for video in body.get("videos", []):
            try:
                stored = media_file(path, "video", str(video))
            except FileNotFoundError:
                return fail(f"video not found: {video}", 404)
            steps.append(Step(f"Extract photos from {stored.name}", project.command(
                ["add-video", name, str(stored), "--json", *(["--delete-video"] if body.get("delete_video") else [])]), name))
        if body.get("check") and not steps:
            steps.append(Step("Check photos", project.command(["check", name, "--json"]), name))
        if not steps:
            return fail("nothing selected to process")
        payload, status = start_job(f"Process stored files for {name}", steps)
        return jsonify(payload), status

    @app.get("/api/job")
    def job_state() -> Response:
        return jsonify(job=None if dash.jobs.job is None else dash.jobs.job.to_dict())

    @app.post("/api/job/cancel")
    def job_cancel() -> Response:
        return jsonify(ok=dash.jobs.cancel())

    return app
