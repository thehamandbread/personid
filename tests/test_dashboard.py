"""Dashboard server tests (plain asserts, like test_core.py): .venv/bin/python tests/test_dashboard.py
A fake `personid` script stands in for the engine and the jobs, so these run in a few seconds with no camera or GPU."""
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from personid.dashboard.app import Dashboard, Project, create_app
from personid.dashboard.processes import JobRunner, Step
from personid.settings import Settings, load_settings, save_settings

TOKEN = "test-token-123"
FAKE = r'''
import json, os, signal, sys, time
people, args = sys.argv[1], sys.argv[2:]
cmd = args[0]
def photos(name):
    return [{"file": f, "status": "ok", "score": 0.7, "note": "best match 0.70"} for f in sorted(os.listdir(os.path.join(people, name))) if f.lower().endswith((".jpg", ".png"))]
def check(name):
    ph = photos(name)
    return {"person": name, "total": len(ph), "accepted": len(ph), "weak": [], "healthy": True, "rejected": [], "photos": ph}
if cmd == "run":
    if os.environ.get("FAKE_RUN") == "boom":
        print("ERROR personid: cannot open camera 4", file=sys.stderr, flush=True); sys.exit(1)
    def stop(*a):
        print("clean exit", file=sys.stderr, flush=True); sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    print("engine started", file=sys.stderr, flush=True)
    while True: time.sleep(0.05)
elif cmd == "check":
    if os.environ.get("FAKE_CHECK") == "boom":
        print("ERROR personid: no photos", file=sys.stderr, flush=True); sys.exit(1)
    print("progress 50%: halfway", file=sys.stderr, flush=True); time.sleep(0.3)
    print(json.dumps(check(args[1])))
elif cmd == "add-video":
    time.sleep(0.2)
    print(json.dumps({"scanned": 10, "usable": 5, "saved": 3, "dropped": 0, "bins": ["front-level"], "video_deleted": "--delete-video" in args, "args": args, "check": check(args[1])}))
'''


class Env:
    def __init__(self, tmp: Path, run_mode: str = "", check_mode: str = ""):
        import os
        os.environ["FAKE_RUN"], os.environ["FAKE_CHECK"] = run_mode, check_mode
        self.root = tmp
        (tmp / "fake.py").write_text(FAKE)
        self.people, self.events = tmp / "people", tmp / "events"
        self.people.mkdir()
        self.events.mkdir()
        project = Project(root=tmp, settings_path=tmp / "dashboard.json", people_dir=self.people, events_dir=self.events,
                          launcher=lambda args: [sys.executable, str(tmp / "fake.py"), str(self.people), *args])
        self.quit_called = []
        self.dash = Dashboard(project, TOKEN, on_quit=lambda: self.quit_called.append(True), verify_peer=lambda environ: True)
        self.app = create_app(self.dash, {"localhost"})
        self.c = self.app.test_client()
        self.c.set_cookie("personid_dashboard", self.dash.token, domain="localhost")   # the SESSION secret, not the launch token

    def wait_job(self, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            job = self.c.get("/api/job").get_json()["job"]
            if job and job["state"] not in ("queued", "running"):
                return job
            time.sleep(0.1)
        raise AssertionError("job did not finish")

    def add_person(self, name="ann"):
        return self.c.post("/api/people", json={"name": name})


def png_bytes(value=120):
    ok, buf = cv2.imencode(".png", np.full((40, 40, 3), value, np.uint8))
    return buf.tobytes()


def mp4_bytes(tmp: Path):
    path = tmp / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()
    return path.read_bytes()


def upload(env, name, files, **form):
    data = {"files": [(io.BytesIO(content), filename) for filename, content in files], **form}
    return env.c.post(f"/api/people/{name}/upload", data=data, content_type="multipart/form-data")


def test_only_our_own_page_may_drive_the_server():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        stranger = env.app.test_client()                                          # no cookie
        assert stranger.get("/api/state").status_code == 403
        assert stranger.get("/?t=wrong").status_code == 403
        assert stranger.get("/?t=%C3%A9").status_code == 403                      # non-ASCII token: refused, not a crash
        assert stranger.get("/api/state", headers={"Cookie": "personid_dashboard=\xe9"}).status_code == 403
        first = stranger.get(f"/?t={TOKEN}")                                      # the launcher URL sets the cookie
        assert first.status_code == 302 and "personid_dashboard" in first.headers["Set-Cookie"]
        assert "HttpOnly" in first.headers["Set-Cookie"] and "SameSite=Strict" in first.headers["Set-Cookie"]
        assert TOKEN not in first.headers["Set-Cookie"] and env.dash.token in first.headers["Set-Cookie"]   # a different secret
        assert stranger.get("/api/state").status_code == 200                      # now allowed
        replay = env.app.test_client()                                            # the address in `ps` is single-use
        assert replay.get(f"/?t={TOKEN}").status_code == 403 and replay.get("/api/state").status_code == 403
        spy = env.app.test_client()
        spy.set_cookie("personid_dashboard", TOKEN, domain="localhost")           # the launch token is not a session cookie
        assert spy.get("/api/state").status_code == 403
        headers = stranger.get("/api/state").headers
        assert headers["X-Content-Type-Options"] == "nosniff" and "default-src 'self'" in headers["Content-Security-Policy"]
        assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
        assert env.c.get("/api/state", headers={"Host": "evil.example"}).status_code == 403          # DNS rebinding
        evil = env.c.post("/api/engine/stop", headers={"Origin": "http://evil.example"})
        assert evil.status_code == 403                                            # another website posting to localhost
        assert env.c.post("/api/engine/stop", headers={"Origin": "http://localhost"}).status_code == 200


def test_the_launch_token_only_works_for_a_program_run_by_our_own_user():
    from personid.dashboard.app import same_user_peer
    table = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
             "   0: 0100007F:C350 0100007F:2269 01 00000000:00000000 00:00000000 00000000  1000        0 1 1 0\n"   # our user, client port 50000
             "   1: 0100007F:C351 0100007F:2269 01 00000000:00000000 00:00000000 00000000  1001        0 2 1 0\n"   # another account
             "   2: 0100007F:2269 0100007F:C350 01 00000000:00000000 00:00000000 00000000  1000        0 3 1 0\n")   # the server's own end
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tcp"
        path.write_text(table)
        env = lambda port: {"REMOTE_PORT": str(port), "SERVER_PORT": "8809"}   # noqa: E731  (0x2269 = 8809)
        assert same_user_peer(env(50000), str(path), uid=1000) is True            # our own program
        assert same_user_peer(env(50001), str(path), uid=1000) is False           # another account on this machine
        assert same_user_peer(env(40000), str(path), uid=1000) is False           # unknown connection: fail closed
        assert same_user_peer({}, str(path), uid=1000) is False                   # no port information: fail closed
        assert same_user_peer(env(50000), str(Path(tmp) / "missing"), uid=1000) is False   # table unreadable: fail closed
    with tempfile.TemporaryDirectory() as tmp:
        env_ = Env(Path(tmp))
        env_.dash.verify_peer = lambda environ: False                              # a different user holds the secret
        client = env_.app.test_client()
        assert client.get(f"/?t={TOKEN}").status_code == 403
        env_.dash.verify_peer = lambda environ: True                               # and our own window can still use it
        assert client.get(f"/?t={TOKEN}").status_code == 302                       # the refusal did not spend the token


def test_people_create_toggle_delete_and_name_rules():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        for bad in ("../x", "a/b", ".hidden", "", "  ", "-x", "--json", "-h"):
            assert env.add_person(bad).status_code == 400, bad
        assert env.add_person("ann").status_code == 200 and env.add_person("ann").status_code == 409
        env.add_person("bob")
        people = env.c.get("/api/state").get_json()["people"]
        assert [(p["name"], p["enabled"]) for p in people] == [("ann", True), ("bob", True)]   # no settings: everyone
        assert env.c.post("/api/people/bob/enabled", json={"enabled": False}).status_code == 200
        assert load_settings(env.root / "dashboard.json").enabled == ["ann"]                    # persisted for the engine
        assert env.add_person("cy").status_code == 200
        assert load_settings(env.root / "dashboard.json").enabled == ["ann", "cy"]              # new people start enabled
        assert env.c.post("/api/people/bob/enabled", json={"enabled": True}).status_code == 200
        assert env.c.post("/api/people/..%2F..%2Fx/enabled", json={"enabled": True}).status_code in (400, 404)
        assert env.c.delete("/api/people/ann").status_code == 200 and not (env.people / "ann").exists()
        assert "ann" not in (load_settings(env.root / "dashboard.json").enabled or [])


def test_upload_saves_safely_rejects_bad_files_runs_the_check_and_shows_badges():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        assert upload(env, "ghost", [("a.png", png_bytes())]).status_code == 404            # person must exist first
        env.add_person("ann")
        before = load_settings(env.root / "dashboard.json").refresh.get("ann", 0)
        resp = upload(env, "ann", [("../../evil name!.png", png_bytes()), ("fake.jpg", b"this is not an image"),
                                   ("notes.txt", b"hello"), ("ok.jpeg", png_bytes(200))])
        body = resp.get_json()
        assert resp.status_code == 200 and body["saved"] == {"photos": 2, "videos": 0}
        assert sorted(s["file"] for s in body["skipped"]) == ["fake.jpg", "notes.txt"]
        names = sorted(p.name for p in (env.people / "ann").iterdir())
        assert len(names) == 2 and all(n.endswith((".png", ".jpg")) for n in names)           # generated names, nothing else
        assert not any("evil" in str(p) for p in Path(tmp).parent.glob("evil*"))              # nothing escaped the folder
        assert any(n.startswith("evil_name_") for n in names)                                 # sanitised, readable
        assert env.c.post("/api/people/ann/upload", data={}, content_type="multipart/form-data").status_code == 400
        job = env.wait_job()
        assert job["state"] == "done" and job["results"][0]["accepted"] == 2 and job["percent"] == 100
        assert any("progress 50%" in ln for ln in job["lines"])
        files = env.c.get("/api/people/ann/files").get_json()
        assert [p["status"] for p in files["photos"]] == ["ok", "ok"] and files["check"]["healthy"] is True
        assert load_settings(env.root / "dashboard.json").refresh.get("ann", 0) > before       # a running engine reloads ann only
        photo = files["photos"][0]["file"]
        assert env.c.get(f"/api/people/ann/photo/{photo}?thumb=1").mimetype == "image/jpeg"
        assert env.c.get(f"/api/people/ann/photo/{photo}").status_code == 200
        assert env.c.get("/api/people/ann/photo/..%2Fdashboard.json").status_code == 404       # nothing outside the folder
        assert env.c.get("/api/people/ann/photo/.check.json").status_code == 404
        assert env.c.delete(f"/api/people/ann/photo/{photo}").status_code == 200
        assert len(env.c.get("/api/people/ann/files").get_json()["photos"]) == 1
        too_many = upload(env, "ann", [(f"p{i}.png", png_bytes()) for i in range(51)])
        assert too_many.status_code == 400


def test_video_upload_goes_to_the_videos_folder_and_runs_add_video():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        env.add_person("ann")
        resp = upload(env, "ann", [("clip.mp4", mp4_bytes(Path(tmp))), ("x.mp4", b"not a video at all")], delete_video="1")
        assert resp.status_code == 200 and resp.get_json()["saved"] == {"photos": 0, "videos": 1}
        stored = list((env.people / "ann" / "videos").glob("*.mp4"))
        assert len(stored) == 1 and stored[0].stat().st_mode & 0o777 == 0o600
        job = env.wait_job()
        result = job["results"][0]
        assert job["state"] == "done" and result["saved"] == 3 and "--delete-video" in result["args"]
        assert env.c.get("/api/people/ann/files").get_json()["videos"][0]["file"] == stored[0].name
        again = env.c.post("/api/people/ann/process", json={"videos": [stored[0].name]})           # choose a stored file
        assert again.status_code == 200 and "--delete-video" not in again.get_json()["job"]["step_label"]
        env.wait_job()
        assert env.c.post("/api/people/ann/process", json={"videos": ["../../x.mp4"]}).status_code == 404
        assert env.c.post("/api/people/ann/process", json={}).status_code == 400


def test_a_failing_job_reports_why_and_only_one_job_runs_at_a_time():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp), check_mode="boom")
        env.add_person("ann")
        assert upload(env, "ann", [("a.png", png_bytes())]).status_code == 200
        assert upload(env, "ann", [("b.png", png_bytes())]).status_code == 409                  # busy
        job = env.wait_job()
        assert job["state"] == "failed" and "no photos" in job["error"]
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        env.add_person("ann")
        assert upload(env, "ann", [("a.png", png_bytes())]).status_code == 200
        assert env.c.delete("/api/people/ann").status_code == 409                                # not while it is processed
        assert env.c.post("/api/job/cancel").get_json()["ok"] is True
        assert env.wait_job()["state"] == "cancelled"


def test_engine_start_stop_failure_and_camera_lock():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        assert env.c.post("/api/engine/start").status_code == 200
        state = env.c.get("/api/state").get_json()["engine"]
        assert state["running"] is True
        assert env.c.post("/api/engine/start").status_code == 409                               # already running
        assert env.c.post("/api/camera", json={"select": {"index": 5}}).status_code == 409      # camera is in use
        assert env.c.get("/api/camera/live").status_code == 409                                 # no preview while it runs
        assert env.c.get("/api/cameras?probe=1").status_code == 409
        assert env.c.post("/api/engine/stop").status_code == 200
        state = env.c.get("/api/state").get_json()["engine"]
        assert state["running"] is False and state["exit_code"] == 0 and "clean exit" in state["log"]   # SIGINT, graceful
        bad = env.c.post("/api/camera", json={"select": {"bogus": 1}})
        assert bad.status_code == 400 and env.c.post("/api/camera", json={}).status_code == 400
        ok = env.c.post("/api/camera", json={"select": {"device": "/dev/video10"}, "width": 1920, "height": 1080})
        assert ok.status_code == 200
        assert load_settings(env.root / "dashboard.json").camera == {"device": "/dev/video10", "width": 1920, "height": 1080}
        assert env.c.post("/api/camera", json={"select": {"device": "video10"}}).status_code == 400   # must be a /dev path
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp), run_mode="boom")
        failed = env.c.post("/api/engine/start")
        assert failed.status_code == 500 and "cannot open camera 4" in failed.get_json()["error"]


def test_quit_stops_the_engine_and_asks_the_server_to_exit_and_state_reads_presence_and_events():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        (env.events / "presence.json").write_text(json.dumps({"running": True, "updated": "2000-01-01T00:00:00+00:00", "here": []}))
        env.c.post("/api/engine/start")
        assert env.c.get("/api/state").get_json()["engine"]["ready"] is False   # spawned, no frame yet: "Starting"
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        now = now[:-2] + ":" + now[-2:]
        (env.events / "presence.json").write_text(json.dumps({"running": True, "updated": now, "here": [{"name": "ann", "since": now}]}))
        (env.events / "events.jsonl").write_text('{"event": "arrival", "person": "ann"}\nnot json\n{"event": "departure", "person": "ann"}\n')
        state = env.c.get("/api/state").get_json()
        assert state["here"]["here"][0]["name"] == "ann" and state["here"]["running"] is True
        assert state["engine"]["ready"] is True                    # it wrote presence after it started: past "Starting"
        assert [e["event"] for e in env.c.get("/api/events?n=5").get_json()["events"]] == ["arrival", "departure"]
        (env.events / "presence.json").write_text(json.dumps({"running": True, "updated": "2000-01-01T00:00:00+00:00", "here": [{"name": "ann"}]}))
        stale = env.c.get("/api/state").get_json()["here"]
        assert (stale["running"], stale["stale"], stale["here"]) == (False, True, [])   # stale = nobody
        assert env.c.post("/api/quit").status_code == 200
        end = time.time() + 15
        while time.time() < end and not env.quit_called:
            time.sleep(0.1)
        assert env.quit_called and not env.dash.engine_running()


def test_live_preview_streams_frames_and_always_lets_go_of_the_camera():
    import personid.capture as capture
    opened, stopped = [], []

    class FakeCap:
        error = ""

        @classmethod
        def from_config(cls, cam):
            return cls()

        def start(self):
            opened.append(self)
            return self

        def read(self, timeout=1.0):
            time.sleep(0.01)
            return np.full((720, 1280, 3), 90, np.uint8)

        def stop(self):
            stopped.append(self)

    def drain(response):  # what the real server does: keep sending until the stream ends, then close it
        for _ in response.response:
            pass
        response.close()

    real, capture.LatestFrameCapture = capture.LatestFrameCapture, FakeCap
    try:
        with tempfile.TemporaryDirectory() as tmp:
            env = Env(Path(tmp))
            first = env.c.get("/api/camera/live", buffered=False)
            assert first.status_code == 200 and first.mimetype == "multipart/x-mixed-replace"
            chunk = next(iter(first.response))
            assert chunk.startswith(b"--frame") and b"\xff\xd8" in chunk                    # a JPEG part
            threading.Thread(target=drain, args=(first,), daemon=True).start()
            second = env.c.get("/api/camera/live", buffered=False)     # another camera picked: the first lets go first
            assert second.status_code == 200 and stopped == [opened[0]]
            threading.Thread(target=drain, args=(second,), daemon=True).start()
            env.c.post("/api/engine/start")                            # detection takes the camera from the preview
            assert stopped == opened and len(opened) == 2
            assert env.c.get("/api/camera/live").status_code == 409
            env.c.post("/api/engine/stop")
            never_read = env.c.get("/api/camera/live", buffered=False)  # a stream the page dropped before any frame
            never_read.close()
            assert stopped == opened and len(opened) == 3
    finally:
        capture.LatestFrameCapture = real


def test_auto_quit_decisions_and_free_port_and_launcher_entry():
    from personid.dashboard.launcher import desktop_entry
    from personid.dashboard.server import CLOSE_GRACE_S, CRASH_IDLE_S, LAUNCH_GRACE_S, pick_port, quit_reason
    start = 1000.0
    assert quit_reason(start + 5, start, start, 0.0) is None                              # just launched, no request yet
    assert quit_reason(start + LAUNCH_GRACE_S + 1, start, start, 0.0) == "the window stopped responding"   # never opened
    assert quit_reason(start + 60, start, start + 59, 0.0) is None                       # normal polling
    closed = start + 100.0                                                                # page said it was closing
    assert quit_reason(closed + 2, start, closed - 1, closed) is None                     # a reload re-polls within the grace
    assert quit_reason(closed + 2, start, closed + 1, closed) is None                     # it did come back
    assert quit_reason(closed + CLOSE_GRACE_S + 1, start, closed - 1, closed) == "the window was closed"
    assert quit_reason(closed + CLOSE_GRACE_S + 1, start, closed + 1, closed) is None     # polled again after closing: stay
    assert quit_reason(start + 60 + CRASH_IDLE_S + 1, start, start + 60, 0.0) == "the window stopped responding"
    port = pick_port(0)
    assert 1024 < port < 65536
    import socket
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        taken = busy.getsockname()[1]
        assert pick_port(taken) != taken                                                  # preferred port busy: another is chosen
    entry = desktop_entry(Path("/home/me/My Projects/app"), Path("/home/me/My Projects/config.toml"), python="/home/me/My Projects/.venv/bin/python", icon=Path("/x/app.svg"))
    assert 'Exec="/home/me/My Projects/.venv/bin/python" -m personid -c "/home/me/My Projects/config.toml" dashboard' in entry
    assert "Path=/home/me/My Projects/app" in entry and "Terminal=false" in entry and "Icon=/x/app.svg" in entry
    assert "Exec=/usr/bin/python3 -m personid dashboard\n" in desktop_entry(Path("/p"), None, python="/usr/bin/python3")   # no config, no quotes needed


def test_cancel_never_leaves_a_step_running():
    with tempfile.TemporaryDirectory() as tmp:
        slow = Path(tmp) / "slow.py"
        slow.write_text("import os, sys, time\nprint('pid', os.getpid(), file=sys.stderr, flush=True)\ntime.sleep(60)\n")
        quick = Path(tmp) / "quick.py"
        quick.write_text("import json\nprint(json.dumps({'person': 'ann'}))\n")
        for delay in (0.0, 0.15, 0.5, 1.0):            # cancel before, between and during steps
            runner = JobRunner(Path(tmp))
            steps = [Step("quick", [sys.executable, str(quick)], "ann"), Step("slow", [sys.executable, str(slow)], "ann"),
                     Step("slow again", [sys.executable, str(slow)], "ann")]
            job = runner.submit("x", steps)
            time.sleep(delay)
            runner.cancel()
            end = time.time() + 20
            while time.time() < end and job.state in ("queued", "running"):
                time.sleep(0.05)
            assert job.state == "cancelled", (delay, job.state)
            for line in job.lines:
                match = re.match(r"pid (\d+)", line)
                if match:
                    time.sleep(0.2)
                    try:
                        os.kill(int(match.group(1)), 0)
                        raise AssertionError(f"step still running after cancel (delay {delay}): pid {match.group(1)}")
                    except ProcessLookupError:
                        pass


def test_concurrent_toggles_never_lose_an_update_and_a_broken_settings_file_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        names = [f"p{i}" for i in range(12)]
        for n in names:
            env.add_person(n)
        env.add_person("keeper")

        def toggle(n):
            client = env.app.test_client()
            client.set_cookie("personid_dashboard", env.dash.token, domain="localhost")
            assert client.post(f"/api/people/{n}/enabled", json={"enabled": False}).status_code == 200
        threads = [threading.Thread(target=toggle, args=(n,)) for n in names]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert load_settings(env.root / "dashboard.json").enabled == ["keeper"]               # a lost update would leave some on
        (env.root / "dashboard.json").write_text("{not json")
        state = env.c.get("/api/state")
        assert state.status_code == 200 and "dashboard.json" in state.get_json()["settings_error"]   # reported, not fatal
        assert len(state.get_json()["people"]) == 13 and state.get_json()["camera"]["width"] > 0
        assert env.c.post("/api/people/keeper/enabled", json={"enabled": True}).status_code == 500   # writes refuse, clearly
        (env.root / "dashboard.json").unlink()
        assert env.c.get("/api/state").get_json()["settings_error"] == ""


def test_launch_names_the_session_and_sessions_list_rename_and_filter_events():
    from personid.session import Session
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        assert env.c.post("/api/engine/start", json={"session": " -kitchen\n test "}).status_code == 200
        assert env.dash.engine.cmd[-1] == "--session=-kitchen test"   # one argument: a leading "-" is not an option
        env.c.post("/api/engine/stop")
        old = Session(env.events, "first")
        new = Session(env.events, "second")
        listed = env.c.get("/api/sessions").get_json()["sessions"]
        assert [x["name"] for x in listed] == ["second", "first"]      # newest first
        renamed = env.c.post(f"/api/sessions/{old.id}", json={"name": "Kitchen"})
        assert renamed.status_code == 200 and renamed.get_json()["session"]["name"] == "Kitchen"
        assert env.c.post("/api/sessions/..%2Fx", json={"name": "x"}).status_code == 404
        assert env.c.post("/api/sessions/2020-01-01_000000", json={"name": "x"}).status_code == 404
        assert env.c.post(f"/api/sessions/{old.id}", json={"name": "  "}).status_code == 400
        kept = env.c.post(f"/api/sessions/{old.id}", json={"keep": True}).get_json()["session"]
        assert kept["keep"] is True and kept["name"] == "Kitchen"
        assert env.c.post(f"/api/sessions/{old.id}", json={"keep": "yes"}).status_code == 400
        (env.events / "events.jsonl").write_text(
            json.dumps({"event": "arrival", "person": "ann", "session": old.id}) + "\n" +
            json.dumps({"event": "unknown", "track": 2, "session": new.id}) + "\nnot json\n")
        assert [e["event"] for e in env.c.get(f"/api/events?session={new.id}").get_json()["events"]] == ["unknown"]
        with (env.events / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"event": "departure", "person": "ann"}) + "\n")   # from before sessions existed
        assert [e["event"] for e in env.c.get("/api/events?session=none").get_json()["events"]] == ["departure"]
        (env.events / "snapshots").mkdir()
        (env.events / "snapshots" / "a_-unknown_2.jpg").write_bytes(b"jpg")
        assert env.c.get("/api/snapshots/a_-unknown_2.jpg").data == b"jpg"
        assert env.c.get("/api/snapshots/..%2Fevents.jsonl").status_code == 404


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
