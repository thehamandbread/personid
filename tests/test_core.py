"""Plain-assert tests (no pytest needed): .venv/bin/python tests/test_core.py"""
import json
import time
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

from personid.config import ConfigError, load_config
from personid.tracker import Tracker

B = lambda *v: np.array(v, np.float32)  # noqa: E731


def frame_cfg():
    """Defaults, but with liveness judging every face: the fakes' faces are 20 px, under the real 60 px floor."""
    from dataclasses import replace
    from personid.config import LivenessCfg
    return replace(load_config(None), liveness=LivenessCfg(min_face_px=0))


def test_tracker_keeps_identity_and_expires():
    t = Tracker(iou_min=0.3, max_age_s=1.0)
    a = t.update([B(0, 0, 100, 100)], 0.0)[0]
    b = t.update([B(5, 5, 105, 105)], 0.1)[0]
    assert a.id == b.id
    c = t.update([B(500, 500, 600, 600)], 0.2)[0]
    assert c.id != a.id
    t.update([B(500, 500, 600, 600)], 5.0)
    assert [x.id for x in t.tracks] == [c.id]  # first track expired


def test_resolve_needs_votes_and_body_rules():
    t = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    t.observe(True, "face", "ann")
    assert t.resolve(2, 3) is None
    t.observe(True, "face", "ann")
    assert t.resolve(2, 3) == ("ann", "face")
    # body-only track (screen/photo without a detectable face) must never resolve
    s = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    for _ in range(5):
        s.observe(None, "body", "bob")
    assert s.resolve(2, 3) is None
    # after one live face vote, body evidence holds identity
    s.observe(True, "face", "bob")
    assert s.resolve(2, 3) == ("bob", "body")
    # a single unjudgeable frame or one spoof blip must not disable it...
    s.observe(None, None, None)
    s.observe(False, None, None)
    assert s.resolve(2, 3) == ("bob", "body")
    # ...but mostly-spoof tracks lose body identity
    s.observe(False, None, None)
    assert s.resolve(2, 3) is None


class FakePA:
    def __init__(self):
        self.registered = []

    def register(self, name, images):
        self.registered.append(name)
        return types.SimpleNamespace(accepted=len(images), rejected=[])

    def get(self, image):
        return [types.SimpleNamespace(face=types.SimpleNamespace(embedding=np.ones(3, np.float32), bbox=B(0, 0, 8, 8)))]


class FakeFace:
    def __init__(self):
        self.embedding, self.kps, self.bbox = np.ones(4, np.float32), np.zeros((5, 2), np.float32), B(10, 10, 30, 30)


class FakePerson:
    def __init__(self, body=B(0, 0, 100, 200)):
        self.face, self.body_bbox, self.reid_feature = FakeFace(), body, None


class FakeGate:
    def __init__(self, verdict):
        self.verdict = verdict

    def check(self, image, face):
        from personid.liveness import Verdict
        return Verdict(self.verdict, None)


class GatedPA:
    """Matches 'ann' by face only while the face still has an embedding."""
    def __init__(self):
        self.updated = []

    def get(self, frame):
        return [FakePerson()]

    def match(self, persons):
        return [types.SimpleNamespace(person_id="ann" if p.face.embedding is not None else None,
                                      matched_by="face" if p.face.embedding is not None else None, similarity=0.7)
                for p in persons]

    def update(self, matches):
        self.updated.append(len(matches))


class FakeNotifier:
    def __init__(self):
        self.arrivals, self.departures, self.events = [], [], []

    def record(self, event, **fields):
        self.events.append((event, fields))

    def unknown(self, track_id, image, reason, **details):
        self.events.append(("unknown", {"track": track_id, "reason": reason, **details}))

    def arrival(self, name, track_id, matched_by, image, here_now=(), details=None):
        self.arrivals.append((name, matched_by, image.shape))

    def departure(self, name, visit_s=None):
        self.departures.append(name)


def _run_frames(verdict, n=4):
    from personid.cli import process_frame
    cfg = frame_cfg()
    from personid.presence import Presence
    pa, notifier, tracker = GatedPA(), FakeNotifier(), Tracker(0.3, 2.0)
    presence = Presence(30.0, None)
    frame = np.zeros((400, 400, 3), np.uint8)
    for i in range(n):
        process_frame(pa, FakeGate(verdict), tracker, presence, notifier, cfg, frame, i * 0.1)
    return pa, notifier


def test_live_face_announces_once_with_cropped_snapshot():
    pa, notifier = _run_frames(True)
    assert [a[:2] for a in notifier.arrivals] == [("ann", "face")]
    assert notifier.arrivals[0][2][0] < 400  # cropped, not the full frame... person box is 200 high + pad
    assert pa.updated[0] == 1


def test_non_live_or_unjudgeable_face_never_announces_or_teaches():
    for verdict in (False, None):
        pa, notifier = _run_frames(verdict)
        assert notifier.arrivals == [], verdict
        assert all(n == 0 for n in pa.updated), verdict


def test_crop_person_stays_inside_frame():
    from personid.cli import crop_person
    out = crop_person(np.zeros((100, 100, 3), np.uint8), B(-20, -20, 50, 120))
    assert out.shape[0] <= 100 and out.shape[1] <= 100 and out.size > 0


def test_validate_name():
    from personid.identity import validate_name
    assert validate_name("ann") == "ann"
    for bad in ("../x", "a/b", ".hidden", " ", "", "-x", "--json", "-h"):
        try:
            validate_name(bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_bench_helpers():
    from personid.bench import GpuMonitor, format_markdown, parse_clip_args, stats
    assert parse_clip_args(["1=a.mp4", "6=b.mp4"]) == {1: Path("a.mp4"), 6: Path("b.mp4")}
    for bad in ("a.mp4", "0=a.mp4", "x=a.mp4", "3="):
        try:
            parse_clip_args([bad])
            raise AssertionError(bad)
        except ValueError:
            pass
    mean, p95 = stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert mean == 22.0 and 4.0 < p95 <= 100.0
    assert GpuMonitor.parse("12, 1755, 64, 33.12, 0x0000000000000028") == (12.0, 1755.0, 64.0, 33.12, 0x28)
    assert GpuMonitor.parse("[N/A], 1755, 64, [N/A], 0x0")[0] is None
    assert GpuMonitor.parse("garbage") is None
    mon = GpuMonitor()
    mon.samples = [(1.0, 50, 1800, 60, 30, 0), (2.0, 70, 1200, 80, 40, 0x28), (9.0, 99, 1, 99, 99, 0x40)]
    s = mon.summarize(0.5, 3.0)
    assert s["util"] == 60 and s["sm_min"] == 1200 and s["temp_max"] == 80
    assert s["throttle"] == ["hw_slowdown", "sw_thermal"] and mon.summarize(5, 6) is None
    meta = dict(when="t", gpu="g", ort="1", providers=["CUDAExecutionProvider"], seconds=1, warmup=1,
                display=True, clips="1p=a", gallery="x")
    cell = dict(model="cheetah_s", people=3, res="2160p", liveness=True, ok=True, upscaled=True, fps=20.0,
                frame_mean=50.0, frame_p95=60.0, people_seen=1.0, stages={"get": 40.0}, gpu=s)
    md = format_markdown(meta, [cell, dict(cell, ok=False, error="boom")], ["note"])
    assert "2160p*" in md and "⚠" in md and "FAILED: boom" in md and "not run: note" in md


def test_fit_frame_keeps_aspect_and_pads():
    from personid.bench import fit_frame
    portrait = np.full((1920, 1080, 3), 255, np.uint8)
    out, upscaled = fit_frame(portrait, 1280, 720)
    assert out.shape == (720, 1280, 3) and not upscaled
    assert out[:, :10].max() == 0 and out[:, 640].min() == 255  # black bars left, content centred
    same, up = fit_frame(np.zeros((720, 1280, 3), np.uint8), 1280, 720)
    assert same.shape == (720, 1280, 3) and not up
    big, up = fit_frame(np.zeros((720, 1280, 3), np.uint8), 3840, 2160)
    assert big.shape == (2160, 3840, 3) and up


def test_report_stage_names_match_pipeline():
    from personid.bench import STAGES
    from personid.cli import process_frame
    from personid.timing import StageTimer
    timer = StageTimer()
    cfg = frame_cfg()
    from personid.presence import Presence
    process_frame(GatedPA(), FakeGate(True), Tracker(0.3, 2.0), Presence(30.0, None), FakeNotifier(), cfg,
                  np.zeros((400, 400, 3), np.uint8), 0.0, timer)
    assert set(timer.samples) <= set(STAGES) and {"get", "liveness", "match", "tracker"} <= set(timer.samples)


def _kps(yaw=0.0, pitch=0.55):
    """5 landmarks for a face with eye distance 40 px and eye-to-mouth distance 60 px."""
    eye_y, eye_mid_x = 100.0, 200.0
    return np.array([[eye_mid_x - 20, eye_y], [eye_mid_x + 20, eye_y], [eye_mid_x + yaw * 40, eye_y + pitch * 60],
                     [eye_mid_x - 15, eye_y + 60], [eye_mid_x + 15, eye_y + 60]], np.float32)


def test_pose_metrics_and_classification():
    from personid.config import EnrollCfg
    from personid.enroll import pose_metrics, pose_ok
    cfg = EnrollCfg()
    yaw, pitch = pose_metrics(_kps(0.0, 0.55))
    assert abs(yaw) < 1e-6 and abs(pitch - 0.55) < 1e-6
    assert pose_metrics(np.zeros((5, 2))) is None
    assert pose_ok("front", 0.0, 0.55, None, cfg) and not pose_ok("front", 0.3, 0.55, None, cfg)
    assert pose_ok("left", -0.35, 0.55, 0.55, cfg) and not pose_ok("left", 0.35, 0.55, 0.55, cfg)
    assert pose_ok("right", 0.35, 0.55, 0.55, cfg) and not pose_ok("right", 0.9, 0.55, 0.55, cfg)  # too far
    assert pose_ok("up", 0.0, 0.40, 0.55, cfg) and not pose_ok("up", 0.0, 0.55, 0.55, cfg)
    assert pose_ok("down", 0.0, 0.70, 0.55, cfg) and not pose_ok("down", 0.0, 0.40, 0.55, cfg)
    assert not pose_ok("up", 0.0, 0.40, None, cfg)  # no front baseline yet


def _persons(n=1, **face_kw):
    out = []
    for _ in range(n):
        face = FakeFace()
        face.bbox, face.kps, face.det_score = B(100, 100, 300, 300), _kps(), 0.95
        face.embedding = np.eye(4, dtype=np.float32)[0]
        for k, v in face_kw.items():
            setattr(face, k, v)
        out.append(types.SimpleNamespace(face=face))
    return out


def test_enroll_evaluate_rules():
    from personid.config import EnrollCfg
    from personid.enroll import STEPS, EnrollState, evaluate
    cfg, front = EnrollCfg(), STEPS[0]
    sharp = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    flat = np.full((400, 400, 3), 128, np.uint8)
    run = lambda persons, frame=sharp, state=None, gate=True, now=100.0: evaluate(  # noqa: E731
        front, frame, persons, state or EnrollState(), cfg, FakeGate(gate), now)
    assert run(_persons(1))[0]
    assert "More than one" in run(_persons(2))[1] and "No face" in run([])[1]
    assert "closer" in run(_persons(1, bbox=B(100, 100, 150, 150)))[1]
    assert "not clear" in run(_persons(1, det_score=0.3))[1]
    assert "blurry" in run(_persons(1), frame=flat)[1]
    assert "Liveness" in run(_persons(1), gate=False)[1] and "Liveness" in run(_persons(1), gate=None)[1]
    state = EnrollState(embeddings=[np.eye(4, dtype=np.float32)[0]], last_accept=0.0)
    assert "similar" in run(_persons(1), state=state, now=100.0)[1]       # near-duplicate embedding
    assert "Hold" in run(_persons(1), state=EnrollState(last_accept=99.9))[1]  # too soon after last photo
    assert "LEFT" in evaluate(STEPS[1], sharp, _persons(1), EnrollState(), cfg, FakeGate(True), 100.0)[1]


def test_nearest_other_keeps_pose_variants_and_flags_the_odd_photo():
    from personid.enroll import nearest_other
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    fronts = [unit(1, 0.05 * i, 0, 0) for i in range(6)]
    left_a, left_b = unit(0.4, 0, 0.9, 0), unit(0.42, 0.02, 0.9, 0)  # turned: far from the fronts, close to each other
    odd = unit(0, 0, 0, 1)
    scores = nearest_other(fronts + [left_a, left_b, odd])
    assert min(scores[:8]) > 0.9, scores   # the turned pair is NOT flagged just because fronts dominate
    assert scores[8] < 0.1                 # a different face is


def test_remove_deletes_photos_snapshots_and_event_lines():
    from personid.config import Config
    from personid.enroll import remove_person
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d = root / "people" / "ann"
        d.mkdir(parents=True)
        (d / "01_front.jpg").write_bytes(b"x")
        snaps = root / "events" / "snapshots"
        snaps.mkdir(parents=True)
        for f in ("20260101-101010_ann_1.jpg", "20260101-101010_ann_b_2.jpg", "20260101-101010_bob_3.jpg"):
            (snaps / f).write_bytes(b"x")
        events = root / "events" / "events.jsonl"
        events.write_text('{"person": "ann", "track": 1}\n{"person": "bob", "track": 3}\nnot json\n')
        cfg = Config(people_dir=root / "people", events_dir=root / "events")
        assert remove_person(cfg, "ann", confirmed=True) == 0
        assert not d.exists()
        assert sorted(p.name for p in snaps.iterdir()) == ["20260101-101010_ann_b_2.jpg", "20260101-101010_bob_3.jpg"]
        assert events.read_text() == '{"person": "bob", "track": 3}\nnot json\n'
        for bad in ("nobody", "../people"):
            try:
                remove_person(cfg, bad, confirmed=True)
                raise AssertionError(bad)
            except (RuntimeError, ValueError):
                pass


def test_check_refuses_missing_or_empty_folder_without_loading_models():
    from personid.config import Config
    from personid.enroll import run_check
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(people_dir=Path(tmp))
        (Path(tmp) / "empty").mkdir()
        for name in ("nobody", "empty"):
            try:
                run_check(cfg, name)
                raise AssertionError(name)
            except RuntimeError:
                pass


def test_video_pick_face_uses_existing_photos_as_anchor():
    from personid.enroll import pick_face
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    me, other, almost_me = unit(1, 0, 0, 0), unit(0, 1, 0, 0), unit(0.9, 0.1, 0, 0)
    face = lambda e: types.SimpleNamespace(embedding=e)  # noqa: E731
    mine, theirs = face(me), face(other)
    assert pick_face([theirs, mine], [me], 0.55) is mine            # picks me out of two people
    assert pick_face([theirs], [me], 0.55) is None                  # nobody like me in this frame
    assert pick_face([mine, face(almost_me)], [me], 0.55) is None   # two near-identical faces: do not guess
    assert pick_face([mine], [], 0.55) is mine                      # no anchors: single face is taken...
    assert pick_face([mine, theirs], [], 0.55) is None              # ...but never when others are present


def test_video_select_diverse_spreads_poses_and_drops_duplicates():
    from personid.config import EnrollCfg
    from personid.enroll import Candidate, select_diverse
    cfg = EnrollCfg()
    rng = np.random.default_rng(3)
    emb = lambda: (lambda v: v / np.linalg.norm(v))(rng.normal(size=64).astype(np.float32))  # noqa: E731
    cands = [Candidate(q, yaw, 0.55, emb(), np.zeros((4, 4, 3), np.uint8))
             for q, yaw in [(300, 0.0), (290, 0.01), (280, 0.02), (100, -0.4), (90, 0.4)]]
    twin = Candidate(250, 0.0, 0.55, cands[0].embedding, np.zeros((4, 4, 3), np.uint8))  # same face as the best
    chosen = select_diverse(cands + [twin], max_photos=10, cfg=cfg)
    assert {c.bin for c in chosen} == {"front-level", "left-level", "right-level"}  # weaker side views still chosen
    assert twin not in chosen and len(chosen) == 4                                    # 2 fronts max + left + right
    assert len(select_diverse(cands, max_photos=2, cfg=cfg)) == 2 and select_diverse([], 5, cfg) == []


def test_presence_arrival_once_departure_after_timeout_and_rearrival():
    from personid.presence import Presence
    pr = Presence(timeout_s=10.0, path=None)
    assert pr.update({"ann"}, 0.0) == (["ann"], [])
    assert pr.update({"ann", "bob"}, 1.0) == (["bob"], [])          # ann is not announced again
    assert pr.update({"bob"}, 5.0) == ([], [])                      # ann missing 4 s: still here (track gaps)
    assert pr.here() == ["ann", "bob"]
    assert pr.update({"bob"}, 12.0) == ([], ["ann"])                # missing 11 s > 10 s timeout: left
    assert pr.update({"ann", "bob"}, 13.0) == (["ann"], [])         # a real second arrival


def test_presence_file_heartbeat_stop_and_here_command_text():
    import datetime as dt
    import json
    from personid.presence import Presence, describe_presence
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events" / "presence.json"
        pr = Presence(30.0, path, heartbeat_s=10.0)
        writes, real_write = [], pr._write
        pr._write = lambda now, running: (writes.append(running), real_write(now, running))[1]  # count, not mtimes
        pr.update({"ann"}, 0.0)
        data = json.loads(path.read_text())
        assert data["running"] is True and [h["name"] for h in data["here"]] == ["ann"]
        pr.update({"ann"}, 1.0)                                    # no change and inside the heartbeat: no rewrite
        assert len(writes) == 1
        pr.update({"ann"}, 11.0)                                   # heartbeat due
        assert len(writes) == 2
        text, current = describe_presence(path)
        assert current and text.startswith("Here now (1): ann")
        later = dt.datetime.now().astimezone() + dt.timedelta(seconds=120)
        text, current = describe_presence(path, now=later)         # nobody refreshed it: stale
        assert not current and "not running" in text and "ann" in text
        pr.stop()
        text, current = describe_presence(path)
        assert not current and json.loads(path.read_text())["running"] is False
        assert describe_presence(Path(tmp) / "missing.json")[1] is False


def test_process_frame_announces_arrival_once_and_departure_when_gone():
    from personid.cli import process_frame
    from personid.presence import Presence
    cfg = frame_cfg()
    pa, notifier, tracker, presence = GatedPA(), FakeNotifier(), Tracker(0.3, 2.0), Presence(5.0, None)
    frame = np.zeros((400, 400, 3), np.uint8)
    for i in range(4):
        process_frame(pa, FakeGate(True), tracker, presence, notifier, cfg, frame, i * 0.1)
    assert len(notifier.arrivals) == 1 and notifier.departures == []
    pa.get = lambda f: []                                           # the person walks out of frame
    process_frame(pa, FakeGate(True), tracker, presence, notifier, cfg, frame, 3.0)
    assert notifier.departures == []                                # gone only 2.7 s of the 5 s timeout
    process_frame(pa, FakeGate(True), tracker, presence, notifier, cfg, frame, 9.0)
    assert notifier.departures == ["ann"] and presence.here() == []


class FakeResponse:
    def __init__(self, status, retry_after=None):
        self.status_code, self.ok = status, status < 400
        self.headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}


def _deliver(outcomes):
    """Run Notifier.deliver against scripted outcomes; returns (success, sleeps, calls)."""
    import requests
    from personid.config import NotifyCfg
    from personid.notify import Notifier
    sleeps, calls = [], []
    with tempfile.TemporaryDirectory() as tmp:
        n = Notifier(NotifyCfg(topic="t"), Path(tmp), sleep=sleeps.append)

        def request():
            calls.append(1)
            outcome = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        ok = n.deliver(request, "ann")
        n.close()
    return ok, sleeps, len(calls)


def test_push_retries_server_errors_and_network_errors_then_succeeds():
    import requests
    ok, sleeps, calls = _deliver([FakeResponse(503), requests.ConnectionError("down"), FakeResponse(200)])
    assert ok and calls == 3 and sleeps == [1.0, 3.0]
    ok, sleeps, calls = _deliver([FakeResponse(500)])                # never recovers: 3 attempts then give up
    assert not ok and calls == 3 and sleeps == [1.0, 3.0]
    ok, sleeps, calls = _deliver([FakeResponse(200)])
    assert ok and calls == 1 and sleeps == []


def test_push_honours_rate_limit_and_does_not_retry_client_errors():
    ok, sleeps, calls = _deliver([FakeResponse(429, retry_after=2), FakeResponse(200)])
    assert ok and calls == 2 and sleeps == [2.0]                    # waited what the server asked
    ok, sleeps, calls = _deliver([FakeResponse(429, retry_after=3600)])
    assert not ok and calls == 1 and sleeps == []                   # asked for an hour: drop, do not stall the queue
    ok, sleeps, calls = _deliver([FakeResponse(403)])
    assert not ok and calls == 1 and sleeps == []                   # bad topic/auth fails the same way every time


def test_failed_push_does_not_start_the_cooldown_and_close_stops_retries():
    import time
    from personid.config import NotifyCfg
    from personid.notify import Notifier
    with tempfile.TemporaryDirectory() as tmp:
        n = Notifier(NotifyCfg(topic="t"), Path(tmp), sleep=lambda s: None)
        n._send = lambda name, message, attach: False                       # delivery fails
        n._push("ann", None, ["ann"])
        n._pool.shutdown(wait=True)
        assert "ann" not in n._last_push                                    # so a later arrival is NOT suppressed
        n2 = Notifier(NotifyCfg(topic="t"), Path(tmp))                      # real, interruptible waiting
        n2.close()                                                          # shutdown requested
        start, calls = time.monotonic(), []
        ok = n2.deliver(lambda: calls.append(1) or FakeResponse(503), "ann")
        assert not ok and len(calls) == 1 and time.monotonic() - start < 0.5  # gave up at once, no 1 s + 3 s waits


def test_push_message_summary_aliases_and_header_encoding():
    from personid.config import NotifyCfg
    from personid.notify import Notifier, header_value
    with tempfile.TemporaryDirectory() as tmp:
        n = Notifier(NotifyCfg(topic="t", aliases={"ann": "A"}), Path(tmp))
        assert n.message("ann") == "A is here"
        assert n.message("ann", ["ann", "bob"]) == "A is here (also here: bob)"
        n.close()
    assert header_value("ann is here") == "ann is here"
    from email.header import decode_header, make_header
    long_text = "李 is here (also here: " + ", ".join(["Jonathan", "Maximilian", "Bartholomew", "Wilhelmina"]) + ")"
    encoded = header_value(long_text)
    assert encoded.isascii() and "\n" not in encoded and encoded.startswith("=?UTF-8?B?")
    assert str(make_header(decode_header(encoded))) == long_text   # a standard decoder gets the text back
    import requests
    requests.Request("PUT", "http://x/y", headers={"Message": encoded}).prepare()  # requests accepts it


def _track(**kw):
    t = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    for k, v in kw.items():
        setattr(t, k, v)
    return t


def test_box_labels_show_percentages_and_body_only_is_never_red():
    from personid.cli import CYAN, GREEN, RED, YELLOW, label_for
    now = 100.0
    face = _track(face_t=now - 0.2, face_sim=0.71, live_score=0.93)
    assert label_for(face, ("liam", "face"), now) == ("liam  face 47%  live 93%", GREEN)    # (0.71-0.45)/(1-0.45)
    body = _track(face_t=now - 30, body_t=now - 0.2, body_sim=0.88)
    assert label_for(body, ("liam", "body"), now) == ("liam  body 20%", CYAN)       # (0.88-0.85)/(1-0.85): barely over its line
    held = _track(face_t=now - 30, body_t=now - 30)
    assert label_for(held, ("liam", "face"), now) == ("liam  tracking", CYAN)       # held by earlier votes, nothing fresh
    spoof = _track(spoof_frames=3, live_frames=0, live_score=0.41)
    assert label_for(spoof, None, now) == ("unverified face (live 41%)", RED)
    from collections import Counter
    spoof_known = _track(spoof_frames=3, live_frames=1, live_score=0.41, body_votes=Counter(liam=4))
    assert label_for(spoof_known, None, now) == ("liam  unverified face (live 41%)", RED)   # named, still red, not resolved
    far = _track(face_px=24, near_miss=("liam", 0.38))
    assert label_for(far, None, now) == ("unknown: too far (face 24px, need 60+)", YELLOW)   # says WHY, beats a weak near-miss
    held_far = _track(face_px=24, face_t=now - 30, body_t=now - 30)
    assert label_for(held_far, ("liam", "face"), now)[0] == "liam  tracking"                 # an identified person is not "too far"
    near = _track(near_miss=("liam", 0.38))
    assert label_for(near, None, now) == ("unknown (liam: 84% to match)", YELLOW)   # 0.38 of the 0.45 needed
    assert label_for(_track(near_miss=("liam", 0.1)), None, now) == ("unknown", YELLOW)  # too weak to mention
    assert all(label_for(t, r, now)[1] != RED for t, r in ((body, ("liam", "body")), (held, ("liam", "face"))))
    strong_body = _track(face_t=now - 30, body_t=now - 0.2, body_sim=0.95)
    weak_face = _track(face_t=now - 0.2, face_sim=0.46)
    assert label_for(strong_body, ("a", "body"), now)[0].startswith("a  body 67%")  # comparable scales: strong body...
    assert label_for(weak_face, ("a", "face"), now)[0].startswith("a  face 2%")     # ...beats a barely-passing face


def test_a_person_lost_for_three_seconds_keeps_their_identity_with_the_default_config():
    cfg = load_config(None)
    tracker = Tracker(cfg.tracker.iou_min, cfg.tracker.max_age_s)
    first = tracker.update([B(100, 100, 200, 400)], 0.0)[0]
    first.vote("face", "liam")
    first.vote("face", "liam")
    assert tracker.update([], 1.5) == [] and tracker.update([], 3.0) == []     # the detector lost them (the real trace: 3.0 s)
    again = tracker.update([B(110, 105, 210, 405)], 3.1)[0]
    assert again is first and again.resolve(2, 3) == ("liam", "face")          # same track, identity intact
    tracker.update([], 9.0)
    assert tracker.tracks == []                                                # but not forever


def test_second_look_target_rules():
    from personid.config import ZoomCfg
    from personid.liveness import Verdict
    from personid.zoom import second_look_target
    cfg = ZoomCfg()
    big, small = B(0, 0, 200, 200), B(0, 0, 40, 40)
    person = lambda face=None, body=B(0, 0, 100, 300): types.SimpleNamespace(face=face, body_bbox=body, reid_feature=None)  # noqa: E731
    mk_face = lambda bbox, emb=np.ones(4, np.float32): types.SimpleNamespace(bbox=bbox, embedding=emb)  # noqa: E731
    none, by_face, by_body = (types.SimpleNamespace(matched_by=m) for m in (None, "face", "body"))
    live, spoof, unsure = Verdict(True, 0.9), Verdict(False, 0.2), Verdict(None, None)
    assert second_look_target(person(), unsure, none, None, cfg) == "body"                  # silhouette only
    assert second_look_target(person(), unsure, by_body, None, cfg) == "body"               # known by body: confirm the face
    assert second_look_target(person(mk_face(small, None)), unsure, none, None, cfg) == "face"  # face too small to read
    assert second_look_target(person(mk_face(small)), live, none, ("liam", 0.35), cfg) == "face"  # unmatched, resembles liam
    assert second_look_target(person(mk_face(small)), live, none, ("liam", 0.10), cfg) is None    # a stranger: leave alone
    assert second_look_target(person(mk_face(big)), live, none, ("liam", 0.35), cfg) is None      # already enough pixels
    assert second_look_target(person(), unsure, by_face, None, cfg) is None                       # confirmed by face already
    assert second_look_target(person(mk_face(small, None)), spoof, none, None, cfg) is None       # never zoom a rejected spoof
    assert second_look_target(person(body=None), unsure, none, None, cfg) is None


class SilhouettePA:
    """The full frame shows `n` bodies and no faces; a zoomed crop shows a clear face of 'ann' (or none)."""
    def __init__(self, n=1, face_in_crop=True, crop_face_box=(10, 10, 60, 60)):
        self.n, self.face_in_crop, self.crop_face_box, self.crops, self.updated = n, face_in_crop, crop_face_box, 0, []

    def get(self, image):
        if image.shape[:2] == (400, 400):
            return [types.SimpleNamespace(face=None, body_bbox=B(10 + 120 * i, 100, 100 + 120 * i, 350), reid_feature=None)
                    for i in range(self.n)]
        self.crops += 1
        if not self.face_in_crop:
            return []
        face = FakeFace()
        face.bbox, face.kps, face.det_score, face.embedding = B(*self.crop_face_box), _kps(), 0.95, np.eye(4, dtype=np.float32)[0]
        return [types.SimpleNamespace(face=face, body_bbox=None, reid_feature=None)]

    def match(self, persons):
        hit = [p.face is not None and p.face.embedding is not None for p in persons]
        return [types.SimpleNamespace(person_id="ann" if h else None, matched_by="face" if h else None,
                                      similarity=0.71) for h in hit]

    def update(self, matches):
        self.updated.append(len(matches))


def _zoom_run(pa, times, zoom=None):
    from dataclasses import replace
    from personid.cli import process_frame
    from personid.presence import Presence
    cfg = frame_cfg()
    cfg = replace(cfg, zoom=zoom) if zoom is not None else cfg
    notifier, tracker, presence = FakeNotifier(), Tracker(0.3, 2.0), Presence(30.0, None)
    frame = np.zeros((400, 400, 3), np.uint8)
    for t in times:
        process_frame(pa, FakeGate(True), tracker, presence, notifier, cfg, frame, t)
    return notifier


def test_second_look_confirms_a_silhouette_by_zoomed_face_and_never_teaches_the_body():
    pa = SilhouettePA()
    notifier = _zoom_run(pa, [0.0, 0.1, 0.6])        # zooms at 0.0 and 0.6 (0.5 s interval) = 2 face votes
    assert [a[:2] for a in notifier.arrivals] == [("ann", "face")]
    assert pa.crops == 2 and all(n == 0 for n in pa.updated)  # pa.update() only ever sees first-pass face matches
    from personid.config import ZoomCfg
    off = SilhouettePA()
    assert _zoom_run(off, [0.0, 0.1, 0.6], ZoomCfg(enabled=False)).arrivals == [] and off.crops == 0


def test_second_look_judges_liveness_on_the_full_frame_not_the_crop():
    calls = []

    class SpyGate(FakeGate):
        def check(self, image, face):
            calls.append((image.shape[:2], np.array(face.kps)))
            return super().check(image, face)
    from dataclasses import replace
    from personid.cli import process_frame
    from personid.presence import Presence
    cfg = frame_cfg()
    pa = SilhouettePA()
    process_frame(pa, SpyGate(True), Tracker(0.3, 2.0), Presence(30.0, None), FakeNotifier(), cfg,
                  np.zeros((400, 400, 3), np.uint8), 0.0)
    assert pa.crops == 1 and calls                                   # one zoom ran
    shape, kps = calls[-1]
    assert shape == (400, 400)                                       # the whole frame, with its surroundings
    assert kps[0][0] > _kps()[0][0] + 0.5                            # landmarks moved from crop to frame coordinates


def test_second_look_ignores_a_neighbours_face_in_the_crop():
    # the person's body box is x 10..100; the crop spans x 1..109, so a face centred at frame x ~102 is the NEIGHBOUR's
    neighbour = SilhouettePA(crop_face_box=(95, 10, 108, 38))
    notifier = _zoom_run(neighbour, [0.0, 1.2, 3.0])                 # spaced so backoff after each miss has expired
    assert neighbour.crops == 3 and notifier.arrivals == []          # looked, found only someone else's face: no votes
    own = SilhouettePA(crop_face_box=(10, 10, 60, 60))               # a face well inside this body's own top
    assert [a[0] for a in _zoom_run(own, [0.0, 0.6]).arrivals] == ["ann"]


def test_second_look_face_region_only_accepts_the_same_spot():
    from personid.config import ZoomCfg
    from personid.zoom import Zoom, _best_face, zoom_region
    frame = np.zeros((400, 400, 3), np.uint8)
    person = types.SimpleNamespace(face=types.SimpleNamespace(bbox=B(100, 100, 140, 140)), body_bbox=B(80, 80, 200, 380))
    zoom = zoom_region(frame, person, "face", ZoomCfg())
    assert zoom.x == 60 and zoom.y == 60 and zoom.crop.shape[:2] == (120, 120)
    mk = lambda box: types.SimpleNamespace(face=types.SimpleNamespace(bbox=B(*box), embedding=np.ones(4, np.float32)))  # noqa: E731
    same, other = mk((40, 40, 80, 80)), mk((95, 40, 119, 64))      # crop coords: centre (60,60) -> frame (120,120); other -> (167,92)
    assert _best_face([other, same], zoom) is same and _best_face([other], zoom) is None


def test_second_look_backs_off_when_there_is_no_face_and_limits_zooms_per_frame():
    pa = SilhouettePA(face_in_crop=False)            # person facing away: zooming finds nothing
    _zoom_run(pa, [i * 0.1 for i in range(101)])     # 10 s of frames
    assert 4 <= pa.crops <= 7                        # about 6, not the ~20 a fixed 0.5 s retry would do
    from personid.config import ZoomCfg
    one = SilhouettePA(n=3)
    _zoom_run(one, [0.0])
    assert one.crops == 1                            # default max_per_frame = 1 (each look costs ~30 ms)
    two = SilhouettePA(n=3)
    _zoom_run(two, [0.0, 0.1], ZoomCfg(max_per_frame=2))
    assert two.crops == 3                            # 2 on frame one, the person not yet looked at on frame two


class SeqGate:
    """Liveness verdicts in a fixed order, one per call: 'T' live, 'F' spoof, 'N' could not judge."""
    def __init__(self, seq):
        self.seq = iter(seq)

    def check(self, image, face):
        from personid.liveness import Verdict
        return Verdict({"T": True, "F": False, "N": None}[next(self.seq)], None)


def _gated_run(seq, pa=None, times=None):
    from dataclasses import replace
    from personid.cli import process_frame
    from personid.config import ZoomCfg
    from personid.presence import Presence
    cfg = replace(frame_cfg(), zoom=ZoomCfg(enabled=False))
    pa = pa or GatedPA()
    tracker, presence, notifier, rows = Tracker(0.3, 2.0), Presence(30.0, None), FakeNotifier(), []
    gate = SeqGate(seq)
    frame = np.zeros((400, 400, 3), np.uint8)
    tracks = []
    for i in range(len(seq)):
        now = times[i] if times else i * 0.1
        tracks = process_frame(pa, gate, tracker, presence, notifier, cfg, frame, now, trace=rows.append)
    return tracks[0], rows


def test_a_track_that_proved_live_keeps_its_faces_through_unjudged_and_failed_frames():
    track, rows = _gated_run("TTTFNFFFFFF")
    # frames 1-7 keep the face: 3 live, then F/N/F/F while the track is still trusted; from frame 8 failures win.
    # Only the 3 LIVE frames add votes; the kept failed frames just keep the person "seen now" (face_t = frame 7)
    assert track.face_votes["ann"] == 3 and abs(track.face_t - 0.6) < 1e-9
    assert [r["kept"] for r in rows] == [1] * 7 + [0] * 4
    assert [r["trusted"] for r in rows][:8] == [0, 1, 1, 1, 1, 1, 0, 0]   # state AFTER each frame: earned at 2 live, lost at 3 fails
    never, rows2 = _gated_run("NNNNNNNN")                                   # never judged live: never trusted, never votes
    assert sum(never.face_votes.values()) == 0
    mostly_fake, _ = _gated_run("FFTTFFFFFF")                               # a spoof-looking start is never trusted
    assert sum(mostly_fake.face_votes.values()) <= 2


class SwitchPA(GatedPA):
    """A stranger's real face matches nobody for two frames; from the third call the face matches 'ann'
    (as when he holds up a phone showing ann's photo)."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def match(self, persons):
        self.calls += 1
        name = "ann" if self.calls >= 3 else None
        return [types.SimpleNamespace(person_id=name, matched_by="face" if name else None, similarity=0.7)
                for _ in persons]


class FakeCam:
    """A UVC-like camera: remembers what was set. `accepts=False` ignores every write (a camera without exposure control)."""
    def __init__(self, accepts=True):
        import cv2
        self.accepts, self.props = accepts, {cv2.CAP_PROP_AUTO_EXPOSURE: 3.0, cv2.CAP_PROP_EXPOSURE: 156.0, cv2.CAP_PROP_GAIN: 1.0}

    def set(self, prop, value):
        if self.accepts:
            self.props[prop] = float(value)
        return self.accepts

    def get(self, prop):
        return self.props.get(prop, 0.0)


def test_manual_exposure_is_applied_read_back_and_restored():
    import cv2
    from personid.capture import LatestFrameCapture
    cam, cap = FakeCam(), LatestFrameCapture(0, 1280, 720, 30, exposure_ms=8, gain=8)
    assert cap._apply_exposure(cam) and cap._exposure_set
    assert cam.props[cv2.CAP_PROP_AUTO_EXPOSURE] == 1 and cam.props[cv2.CAP_PROP_EXPOSURE] == 80   # 8 ms in 100 us units
    assert cam.props[cv2.CAP_PROP_GAIN] == 8
    cap._restore_exposure(cam)                                         # leaves the laptop camera as we found it
    assert cam.props[cv2.CAP_PROP_AUTO_EXPOSURE] == 3 and cam.props[cv2.CAP_PROP_GAIN] == 1 and not cap._exposure_set
    stubborn, cap2 = FakeCam(accepts=False), LatestFrameCapture(0, 1280, 720, 30, exposure_ms=8)
    assert not cap2._apply_exposure(stubborn) and not cap2._exposure_set   # refused: reported, nothing left to undo
    cfg = load_config(None).camera                                      # default: the camera stays on automatic
    assert cfg.exposure_ms == 0 and cfg.gain == 0 and cfg.digital_gain == 1.0
    for bad in (dict(exposure_ms=-1), dict(digital_gain=0.5), dict(gain=-2)):
        try:
            type(cfg)(**bad)
            raise AssertionError(bad)
        except ValueError:
            pass


class ScriptedVideoCapture:
    """Stands in for cv2.VideoCapture. Each instance follows the next script: a list of 'frame', 'bad' (read returns
    False) or 'error' (read raises cv2.error, like a corrupted MJPEG frame); 'dead' means cannot be opened."""
    scripts, opened = [], []

    def __init__(self, source, backend=None):
        self.source, self.script = source, list(ScriptedVideoCapture.scripts.pop(0))
        self.alive = self.script != ["dead"]
        ScriptedVideoCapture.opened.append(source)

    def isOpened(self):
        return self.alive

    def set(self, *a):
        return True

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}.get(prop, 0.0)

    def read(self):
        import cv2
        import time
        time.sleep(0.002)
        step = self.script.pop(0) if self.script else "frame"
        if step == "error":
            raise cv2.error("imdecode_: !buf.empty()")
        return (step == "frame"), (np.zeros((720, 1280, 3), np.uint8) if step == "frame" else None)

    def release(self):
        pass


def test_capture_survives_a_corrupt_frame_and_reconnects_by_the_stable_device_path():
    import personid.capture as capmod
    real = capmod.cv2.VideoCapture
    ScriptedVideoCapture.scripts = [["frame", "frame", "error", "bad", "bad", "bad", "bad"], ["dead"], ["frame"]]
    ScriptedVideoCapture.opened = []
    capmod.cv2.VideoCapture = ScriptedVideoCapture
    try:
        cap = capmod.LatestFrameCapture(4, 1280, 720, 30, device="/dev/v4l/by-id/usb-X-video-index0")
        cap.fail_limit, cap.retry_s, cap.reconnect_timeout_s = 3, 0.01, 2.0
        cap.start()
        got = [cap.read(timeout=1.0) is not None for _ in range(6)]
        cap.stop()
    finally:
        capmod.cv2.VideoCapture = real
    assert all(got) and cap.error is None                            # frames kept coming after the drop
    assert len(ScriptedVideoCapture.opened) == 3                      # first open, a failed retry, then the good one
    assert set(ScriptedVideoCapture.opened) == {"/dev/v4l/by-id/usb-X-video-index0"}   # never the shifting number 4


def test_capture_gives_up_with_a_clear_error_when_the_camera_never_returns():
    import personid.capture as capmod
    real = capmod.cv2.VideoCapture
    ScriptedVideoCapture.scripts = [["frame", "bad", "bad", "bad"]] + [["dead"]] * 200
    ScriptedVideoCapture.opened = []
    capmod.cv2.VideoCapture = ScriptedVideoCapture
    try:
        cap = capmod.LatestFrameCapture(0, 1280, 720, 30)
        cap.fail_limit, cap.retry_s, cap.reconnect_timeout_s = 3, 0.01, 0.2
        cap.start()
        assert cap.read(timeout=1.0) is not None                      # the first frame
        assert cap.read(timeout=1.5) is None and cap.error and "did not come back" in cap.error
        cap.stop()
    finally:
        capmod.cv2.VideoCapture = real


def test_camera_listing_skips_metadata_nodes_and_offers_stable_paths():
    from personid.cameras import list_cameras
    with tempfile.TemporaryDirectory() as tmp:
        sys_root, id_root = Path(tmp) / "sys", Path(tmp) / "by-id"
        sys_root.mkdir()
        id_root.mkdir()
        for node, name, index in (("video2", "Integrated_Webcam_HD: Integrate", 0), ("video5", "NexiGo HD Webcam: NexiGo HD Web", 0),
                                  ("video6", "NexiGo HD Webcam: NexiGo HD Web", 1), ("video10", "Phone: x", 0)):
            (sys_root / node).mkdir()
            (sys_root / node / "name").write_text(name + "\n")
            (sys_root / node / "index").write_text(f"{index}\n")
        (Path(tmp) / "video5").write_text("")
        (id_root / "usb-NexiGo_Webcam-video-index0").symlink_to(Path(tmp) / "video5")
        cams = list_cameras(sys_root, id_root)
        assert [c["number"] for c in cams] == [2, 5, 10]                      # numeric order, metadata node (video6) skipped
        assert cams[1]["name"] == "NexiGo HD Webcam" and cams[1]["by_id"].endswith("usb-NexiGo_Webcam-video-index0")
        assert cams[0]["by_id"] == "" and cams[2]["by_id"] == ""              # no stable path: caller falls back to the number


def test_trace_files_are_never_overwritten():
    from personid.cli import free_path
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "trace.csv"
        assert free_path(base) == base
        base.write_text("a")
        (Path(tmp) / "trace-1.csv").write_text("b")
        assert free_path(base) == Path(tmp) / "trace-2.csv"


def test_settings_validate_round_trip_and_layer_over_the_config():
    from dataclasses import replace
    from personid.settings import Settings, SettingsError, apply_settings, load_settings, parse_settings, save_settings
    cfg = replace(load_config(None), camera=replace(load_config(None).camera, device="/dev/v4l/by-id/old", index=0))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dashboard.json"
        assert load_settings(path) == Settings() and load_settings(None) == Settings()   # no file: defaults
        save_settings(path, Settings({"index": 5, "width": 1920, "height": 1080}, ["ann"], {"ann": 2}))
        assert oct(path.stat().st_mode & 0o777) == "0o600"                              # owner-only
        loaded = load_settings(path)
        assert loaded == Settings({"index": 5, "width": 1920, "height": 1080}, ["ann"], {"ann": 2})
        cam = apply_settings(cfg, loaded).camera
        assert (cam.index, cam.width, cam.height, cam.device) == (5, 1920, 1080, "")     # index pick clears the old device
        by_path = apply_settings(cfg, Settings({"device": "/dev/video10"})).camera
        assert by_path.device == "/dev/video10" and by_path.index == 0
        assert apply_settings(cfg, Settings()) is cfg                                      # nothing to layer
        path.write_text("{not json")
        try:
            load_settings(path)
            raise AssertionError("broken file must raise")
        except SettingsError as exc:
            assert "dashboard.json" in str(exc)
    assert parse_settings({"refresh": 7}).refresh == {}                                      # legacy single counter: ignored
    for bad in ({"camera": {"width": 0}}, {"camera": {"index": True}}, {"camera": {"bogus": 1}},
                {"camera": {"device": "video0"}}, {"enabled": "ann"}, {"enabled": ["../x"]}, {"refresh": "1"}, {"refresh": {"../x": 1}}, {"refresh": {"ann": "1"}}, {"refresh": True},
                [], {"camera": 3}):
        try:
            parse_settings(bad)
            raise AssertionError(bad)
        except SettingsError:
            pass


class SyncPA:
    def __init__(self):
        self.registered, self.removed = {}, []

    def register(self, name, images):
        self.registered[name] = len(images)
        return types.SimpleNamespace(accepted=len(images), rejected=[])

    def remove_person(self, name):
        self.removed.append(name)
        self.registered.pop(name, None)

    def get(self, image):
        return [types.SimpleNamespace(face=types.SimpleNamespace(embedding=np.eye(3, dtype=np.float32)[0]))]


def test_people_toggles_apply_live_and_a_broken_file_changes_nothing():
    import cv2
    from personid.settings import PeopleSync, Settings, save_settings
    with tempfile.TemporaryDirectory() as tmp:
        people, path = Path(tmp) / "people", Path(tmp) / "dashboard.json"
        for name in ("ann", "bob"):
            (people / name).mkdir(parents=True)
            for i in range(2):
                cv2.imwrite(str(people / name / f"{i}.png"), np.zeros((20, 20, 3), np.uint8))
        (people / ".new").mkdir()
        pa = SyncPA()
        sync = PeopleSync(pa, people, path)
        assert set(sync.initial()) == {"ann", "bob"} and set(sync.refs) == {"ann", "bob"}   # no file: everyone
        assert sync.poll() == ([], [])                                                       # nothing changed
        save_settings(path, Settings(enabled=["ann"]))
        assert sync.poll() == ([], ["bob"]) and pa.removed == ["bob"] and set(sync.refs) == {"ann"}
        assert sync.poll() == ([], [])
        save_settings(path, Settings(enabled=["ann", "bob"]))
        assert sync.poll() == (["bob"], []) and set(sync.loaded) == {"ann", "bob"} and set(sync.refs) == {"ann", "bob"}
        n_removed = len(pa.removed)
        save_settings(path, Settings(enabled=["ann", "bob"], refresh={"ann": 1}))            # ann's photos changed on disk
        assert sync.poll() == ([], []) and pa.removed[n_removed:] == ["ann"]                 # only ann reloaded, bob untouched
        assert set(pa.registered) == {"ann", "bob"} and set(sync.refs) == {"ann", "bob"}
        n_removed = len(pa.removed)
        save_settings(path, Settings(enabled=["ann"], refresh={"ann": 1, "bob": 2}))         # bob switched off (his bump is moot)
        added, removed = sync.poll()
        assert added == [] and removed == ["bob"] and set(sync.loaded) == {"ann"} and pa.removed[n_removed:] == ["bob"]
        path.write_text("{broken")                                                           # half-written / hand-edited
        assert sync.poll() == ([], []) and set(sync.loaded) == {"ann"}                       # keeps looking for ann
        save_settings(path, Settings(enabled=["ghost"]))                                     # names that are not enrolled
        assert sync.poll() == ([], ["ann"]) and sync.loaded == {}


def test_switching_a_person_off_clears_what_the_tracks_and_presence_believe():
    from collections import Counter
    from personid.presence import Presence
    tracker = Tracker(0.3, 2.0)
    a = tracker.update([B(0, 0, 10, 10)], 0.0)[0]
    a.face_votes, a.body_votes, a.near_miss = Counter({"ann": 3, "bob": 1}), Counter({"ann": 2}), ("ann", 0.4)
    tracker.forget("ann")
    assert dict(a.face_votes) == {"bob": 1} and not a.body_votes and a.near_miss is None
    pr = Presence(30.0, None)
    pr.update({"ann", "bob"}, 0.0)
    pr.forget("ann")
    assert pr.here() == ["bob"] and pr.update({"bob"}, 1.0) == ([], [])      # silently gone, no departure event
    pr.forget("nobody")                                                      # harmless


class CheckPA:
    """Embedding chosen by the image's first pixel value: 10/11/12 = three alike faces, 50 = an odd one out, 255 = no face."""
    EMB = {10: (1, 0.02, 0), 11: (1, 0.05, 0), 12: (1, 0.08, 0), 50: (0, 0, 1)}

    def get(self, image):
        v = int(image[0, 0, 0])
        if v == 255:
            return []
        e = np.array(self.EMB[v], np.float32)
        return [types.SimpleNamespace(face=types.SimpleNamespace(embedding=e / np.linalg.norm(e)))]

    def clear_references(self):
        pass

    def register(self, name, images):
        return types.SimpleNamespace(accepted=len(images) - 1, rejected=[{"index": len(images) - 1, "reason": "no_face"}])


def test_analyze_photos_returns_plain_data_for_the_dashboard():
    import json
    import cv2
    from personid.enroll import analyze_photos
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, v in enumerate((10, 11, 12, 50, 255)):
            path = Path(tmp) / f"p{i}.png"
            cv2.imwrite(str(path), np.full((8, 8, 3), v, np.uint8))
            files.append(path)
        result = analyze_photos(CheckPA(), "ann", files, load_config(None))
    json.dumps(result)                                                           # must be JSON-serialisable as is
    by_file = {p["file"]: p for p in result["photos"]}
    assert [by_file[f"p{i}.png"]["status"] for i in range(3)] == ["ok"] * 3     # three alike faces
    assert by_file["p3.png"]["status"] == "weak" and "unlike" in by_file["p3.png"]["note"]     # the odd one out
    assert by_file["p4.png"]["status"] == "weak" and by_file["p4.png"]["score"] is None         # no face at all
    assert result["weak"] == ["p3.png", "p4.png"] and result["accepted"] == 4 and result["total"] == 5
    assert result["rejected"] == [{"file": "p4.png", "reason": "no_face"}] and result["healthy"] is False   # 4 < 5 accepted


def test_cameras_json_offers_a_reliable_setting_for_each_camera():
    import personid.cameras as cams
    fake = [{"node": "/dev/video0", "number": 0, "name": "Laptop", "by_id": ""},
            {"node": "/dev/video5", "number": 5, "name": "NexiGo", "by_id": "/dev/v4l/by-id/usb-Nexi-video-index0"}]
    real_list, real_probe = cams.list_cameras, cams.probe_detail
    cams.list_cameras = lambda *a, **k: [dict(c) for c in fake]
    cams.probe_detail = lambda node, *a, **k: ({"ok": True, "error": "", "grey": node == "/dev/video0", "fps": 29,
                                               "modes": [{"width": 1920, "height": 1080}]})
    try:
        plain = cams.cameras_json(False)
        probed = cams.cameras_json(True)
    finally:
        cams.list_cameras, cams.probe_detail = real_list, real_probe
    assert plain[0]["select"] == {"index": 0} and plain[1]["select"] == {"device": "/dev/v4l/by-id/usb-Nexi-video-index0"}
    assert plain[0]["probed"] is False and plain[0]["modes"] == []                     # nothing opened without --probe
    assert probed[0]["infrared"] is True and probed[1]["infrared"] is False and probed[1]["modes"][0]["width"] == 1920


def test_failed_liveness_frames_never_add_votes():
    t = _track()
    for verdict in (False, None, False):
        t.observe(verdict, "face", "ann", now=1.0, similarity=0.7)
    assert sum(t.face_votes.values()) == 0 and t.face_fresh(1.0) and t.leader is None   # fresh, but no identity earned
    t.observe(True, "face", "ann", now=2.0, similarity=0.7)
    assert t.leader is None                                                              # one live vote: not yet a leader
    t.observe(True, "face", "ann", now=3.0, similarity=0.7)
    assert t.leader == "ann"
    t.observe(False, "body", "bob", now=4.0, similarity=0.9)                             # body evidence is not liveness-gated here
    assert t.body_votes["bob"] == 1


def test_a_trusted_stranger_cannot_hold_up_a_photo_and_become_someone_else():
    pa = SwitchPA()
    track, rows = _gated_run("TTFFFFFF", pa)
    # frames 3-4 fail liveness while the track is still trusted, so the face is KEPT, but it names 'ann' and this track never
    # earned 'ann' through live frames: no votes, no identity, and the body model is never taught from it
    assert sum(track.face_votes.values()) == 0 and track.resolve(2, 3) is None
    assert [r["kept"] for r in rows] == [1, 1, 1, 1, 0, 0, 0, 0] and all(n == 0 for n in pa.updated)  # trust ends once fails win
    ok_pa = GatedPA()                                   # contrast: the same failures on a track that EARNED 'ann'
    earned, _ = _gated_run("TTTFFF", ok_pa)
    assert earned.face_votes["ann"] == 3 and abs(earned.face_t - 0.5) < 1e-9   # 3 live votes; failed frames kept it fresh
    assert ok_pa.updated == [1, 1, 1, 0, 0, 0]           # ...but only the live frames taught the body model


def test_trust_lapses_five_seconds_after_the_last_live_verdict():
    track, rows = _gated_run("TTNNN", times=[0.0, 0.1, 0.2, 6.0, 6.1])
    assert [r["kept"] for r in rows] == [1, 1, 1, 0, 0]   # unjudged frames keep it only while trust is fresh
    assert [r["trusted"] for r in rows][:3] == [0, 1, 1] and rows[3]["trusted"] == 0


def test_vet_match_only_lets_a_failed_frame_confirm_the_earned_identity():
    from collections import Counter
    from personid.tracker import vet_match
    track = _track(face_votes=Counter({"ann": 2}))
    face = lambda name: types.SimpleNamespace(person_id=name, matched_by="face", similarity=0.7)  # noqa: E731
    assert vet_match(face("ann"), False, track).matched_by == "face"      # same person: allowed on a failed frame
    assert vet_match(face("ann"), None, track).matched_by == "face"
    assert vet_match(face("bob"), False, track).matched_by is None         # a different person: dropped
    assert vet_match(face("bob"), True, track).matched_by == "face"        # a live frame is judged on its own
    body = types.SimpleNamespace(person_id="bob", matched_by="body", similarity=0.9)
    assert vet_match(body, False, track).matched_by == "body"              # only FACE matches are vetted
    assert vet_match(face("ann"), False, _track()).matched_by is None      # no earned identity yet: nothing allowed
    assert vet_match(face("ann"), False, _track(face_votes=Counter({"ann": 1}))).matched_by is None  # one live vote is not enough


def test_trace_rows_describe_each_decision():
    from personid.cli import TRACE_FIELDS
    _, rows = _gated_run("TNF")
    assert all(set(r) == set(TRACE_FIELDS) for r in rows)
    assert [r["verdict"] for r in rows] == ["live", "none", "spoof"] and rows[0]["matched_by"] == "face"
    assert rows[0]["track"] == rows[1]["track"] and rows[0]["votes"] == 1 and rows[0]["face_px"] == 20


def test_photo_embedding_shrinks_big_photos_and_wants_exactly_one_face():
    import cv2
    from personid.identity import MAX_PHOTO_SIDE, photo_embedding
    seen = []

    class PA:
        def __init__(self, faces):
            self.faces = faces

        def get(self, image):
            seen.append(image.shape[:2])
            return [types.SimpleNamespace(face=types.SimpleNamespace(embedding=np.ones(3, np.float32)))
                    for _ in range(self.faces)]
    with tempfile.TemporaryDirectory() as tmp:
        big, small = Path(tmp) / "big.png", Path(tmp) / "small.png"
        cv2.imwrite(str(big), np.zeros((3000, 2000, 3), np.uint8))
        cv2.imwrite(str(small), np.zeros((300, 200, 3), np.uint8))
        assert photo_embedding(PA(1), big) is not None
        assert max(seen[-1]) == MAX_PHOTO_SIDE and seen[-1][0] > seen[-1][1]   # shrunk, aspect ratio kept
        assert photo_embedding(PA(1), small) is not None and seen[-1] == (300, 200)  # small photos untouched
        assert photo_embedding(PA(2), small) is None and photo_embedding(PA(0), small) is None
        assert photo_embedding(PA(1), Path(tmp) / "missing.png") is None


def test_closest_reference_and_reference_loader():
    import cv2
    from personid.identity import closest_reference, load_people_and_refs
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    refs = {"ann": np.stack([unit(1, 0, 0), unit(0.9, 0.4, 0)]), "bob": np.stack([unit(0, 1, 0)])}
    name, sim = closest_reference(refs, unit(0.95, 0.3, 0))
    assert name == "ann" and sim > 0.99
    assert closest_reference(refs, unit(0, 0.9, 0.1))[0] == "bob" and closest_reference({}, unit(1, 0, 0)) is None

    class PA:  # a 10x10 photo shows two faces, a 20x20 photo shows one
        def register(self, name, images):
            return types.SimpleNamespace(accepted=len(images), rejected=[])

        def get(self, image):
            n = 2 if image.shape[0] == 10 else 1
            return [types.SimpleNamespace(face=types.SimpleNamespace(embedding=unit(1, 0, 0))) for _ in range(n)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, size in (("ann", 20), ("crowd", 10)):
            (root / name).mkdir()
            cv2.imwrite(str(root / name / "a.png"), np.zeros((size, size, 3), np.uint8))
        (root / ".new").mkdir()
        (root / ".new" / "a.png").write_bytes(b"x")
        _, loaded = load_people_and_refs(PA(), root)
        assert set(loaded) == {"ann"} and loaded["ann"].shape == (1, 3)   # two-face photo and hidden folder skipped


def test_liveness_calibration_finds_a_threshold_or_admits_overlap():
    from personid.calibrate import analyze, verdict_text
    clean = analyze([0.90, 0.95, 0.99], [0.10, 0.30, 0.50], current=0.8)
    assert clean["separable"] and abs(clean["threshold"] - 0.70) < 1e-9 and clean["balanced"] == 1.0
    assert "[liveness]\nthreshold = 0.70" in verdict_text(clean, 0.8)
    messy = analyze([0.5, 0.6, 0.9, 0.95], [0.4, 0.55, 0.7], current=0.8)
    assert not messy["separable"] and 0.5 < messy["balanced"] < 1.0
    assert "OVERLAP" in verdict_text(messy, 0.8) and "depth camera" in verdict_text(messy, 0.8)
    assert messy["real_pass_now"] == 0.5 and abs(messy["fake_blocked_now"] - 1.0) < 1e-9   # the real face is also rejected


def test_extracting_the_same_video_again_adds_nothing_new():
    from personid.enroll import Candidate, without_known
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    mk = lambda e: Candidate(1.0, 0, 0, e, np.zeros(1, np.uint8))  # noqa: E731
    have = [unit(1, 0, 0), unit(0, 1, 0)]                                           # photos the person already has
    same_again, twin, genuinely_new = mk(unit(1, 0.01, 0)), mk(unit(0.02, 1, 0)), mk(unit(0, 0, 1))
    fresh, known = without_known([same_again, twin, genuinely_new], have, 0.90)
    assert fresh == [genuinely_new] and known == 2                                   # only the new pose survives
    assert without_known([same_again], [], 0.90) == ([same_again], 0)                # no existing photos: nothing to compare


def test_video_near_twin_frames_are_dropped_with_the_video_threshold():
    from personid.config import EnrollCfg
    from personid.enroll import VIDEO_DUP_SIMILARITY, Candidate, select_diverse
    base = np.array([1, 0, 0, 0], np.float32)
    twin = np.array([0.93, np.sqrt(1 - 0.93**2), 0, 0], np.float32)  # 0.93 alike: adjacent frames, same pose
    mk = lambda q, e: Candidate(q, 0.0, 0.55, e, np.zeros(1, np.uint8))  # noqa: E731
    cands = [mk(300, base), mk(290, twin)]
    assert len(select_diverse(cands, 10, EnrollCfg())) == 2                                   # old 0.97 rule keeps both
    assert len(select_diverse(cands, 10, EnrollCfg(), dup_similarity=VIDEO_DUP_SIMILARITY)) == 1


def test_video_dominant_cluster_drops_the_other_person():
    from personid.enroll import Candidate, dominant_cluster
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    mk = lambda e: Candidate(1.0, 0, 0, e, np.zeros(1, np.uint8))  # noqa: E731
    me = [mk(unit(1, 0.02 * i, 0, 0)) for i in range(6)]
    friend = [mk(unit(0, 0, 1, 0.02 * i)) for i in range(3)]
    kept = dominant_cluster(friend + me, 0.5)
    assert len(kept) == 6 and {id(c) for c in kept} == {id(c) for c in me}  # bigger group wins, friend removed
    assert dominant_cluster([], 0.5) == [] and len(dominant_cluster(me[:1], 0.5)) == 1


def test_video_crop_stays_clear_of_other_faces_and_is_small():
    from personid.enroll import MAX_CROP_PX, crop_clear_of, encode_crop
    frame = np.zeros((1000, 1000, 3), np.uint8)
    me = B(400, 400, 500, 500)
    assert crop_clear_of(frame, me, []).shape[:2] == (300, 300)                    # full 1.0 padding
    tight = crop_clear_of(frame, me, [B(560, 400, 650, 500)])                      # friend on the right
    assert tight is not None and tight.shape[1] < 300 and tight.shape[1] >= 100    # shrunk, not dropped
    assert crop_clear_of(frame, me, [B(495, 400, 600, 500)]) is None               # overlaps even the tightest crop
    big = encode_crop(np.random.default_rng(0).integers(0, 255, (1500, 1200, 3), dtype=np.uint8))
    decoded = cv2.imdecode(big, cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) == MAX_CROP_PX


def test_video_numbering_and_delete_rule():
    from personid.enroll import next_video_index, should_delete_video
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        assert next_video_index(d) == 1
        for n in ("video_01_front-level.jpg", "video_03_left-level.jpg", "01_front.jpg"):
            (d / n).write_bytes(b"x")
        assert next_video_index(d) == 4  # not 3 (the count + 1), which would overwrite video_03
    assert should_delete_video(True, True, 8)
    assert not should_delete_video(False, True, 8)   # never unless asked
    assert not should_delete_video(True, False, 8)   # folder unhealthy
    assert not should_delete_video(True, True, 2)    # healthy only thanks to old photos: keep the footage


def test_enroll_per_pose_must_be_positive():
    from personid.config import EnrollCfg
    for bad in (0, -1):
        try:
            EnrollCfg(per_pose=bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_load_people_loads_folders_with_photos_and_skips_the_rest():
    from personid.identity import load_people_and_refs
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("ann", "empty", ".new"):
            (root / name).mkdir()
        cv2.imwrite(str(root / "ann" / "a.jpg"), np.full((40, 40, 3), 128, np.uint8))
        (root / ".new" / "a.jpg").write_bytes(b"x")  # hidden staging folder is never loaded
        pa = FakePA()
        assert load_people_and_refs(pa, root)[0] == {"ann": 1}
        assert pa.registered == ["ann"]


def test_blurred_copies_are_extra_references_in_memory_only():
    from personid.identity import BLUR_ANGLES, BLUR_LENGTHS, blurred_copies, line_kernel, load_people_and_refs
    k = line_kernel(5, 0)
    assert abs(k.sum() - 1) < 1e-6 and k[2].sum() > 0.99                     # a horizontal smear
    image = np.zeros((400, 400, 3), np.uint8)
    copies = blurred_copies(image, B(100, 100, 260, 260))                    # a 160 px face
    assert len(copies) == len(BLUR_LENGTHS) * len(BLUR_ANGLES) and copies[0].shape == (200, 200, 3)   # face now 80 px
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ann").mkdir()
        cv2.imwrite(str(root / "ann" / "a.jpg"), image)
        pa = FakePA()
        sent = []
        pa.register = lambda name, images: sent.extend(images) or types.SimpleNamespace(accepted=len(images), rejected=[])
        loaded, refs = load_people_and_refs(pa, root, blur=True)
        assert loaded == {"ann": 1} and refs["ann"].shape == (1 + len(copies), 3)  # counted as one photo, 9 references
        assert len(sent) == 1 + len(copies) and [p.name for p in (root / "ann").iterdir()] == ["a.jpg"]   # nothing written


def test_config_rejects_unknown_keys():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.toml"
        p.write_text("[notify]\ntopik = 'x'\n")
        try:
            load_config(p)
            raise AssertionError("typo must fail")
        except ConfigError:
            pass
        p.write_text("[notify]\ntopic = 'x'\n")
        cfg = load_config(p)
        assert cfg.notify.topic == "x" and cfg.people_dir == Path(tmp).resolve() / "people"


def test_outfit_names_a_faceless_track_only_with_enough_votes_and_never_when_spoofing():
    s = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    for _ in range(7):
        s.observe(None, "body", "bob")
    assert s.resolve(2, 3, 8) is None and s.resolve(2, 3) is None     # 7 < 8, and 0 = outfit naming off
    s.observe(None, "body", "bob")
    assert s.resolve(2, 3, 8) == ("bob", "outfit")
    s.observe(False, None, None)
    assert s.resolve(2, 3, 8) is None                                  # spoof frames outnumber live ones


class OutfitPA(GatedPA):
    """Nobody matches by face or by PersonAnalysis's body line; the body is 0.8 alike to the outfit learned for 'ann'."""
    def __init__(self, face=None):
        super().__init__()
        self.face = face

    def get(self, frame):
        p = FakePerson()
        p.face, p.reid_feature = self.face, np.array([0.8, 0.6], np.float32)
        return [p]

    def match(self, persons):
        return [types.SimpleNamespace(person_id=None, matched_by=None, similarity=None) for _ in persons]


def _outfit_run(face, gate=None):
    from personid.cli import process_frame
    from personid.presence import Presence
    cfg, notifier, tracker = load_config(None), FakeNotifier(), Tracker(0.3, 2.0)
    tracker.learn_outfit("ann", np.array([1.0, 0.0], np.float32))       # taught by a live face earlier this run
    frame = np.zeros((400, 400, 3), np.uint8)
    for i in range(8):
        tracks = process_frame(OutfitPA(face), gate or FakeGate(True), tracker, Presence(30.0, None), notifier, cfg, frame, i * 0.1)
    return tracks[0], notifier


def test_walking_in_facing_away_is_named_by_outfit_but_a_clear_strangers_face_is_not():
    from personid.cli import CYAN, label_for
    track, notifier = _outfit_run(face=None)
    assert [a[:2] for a in notifier.arrivals] == [("ann", "outfit")]
    assert label_for(track, ("ann", "outfit"), 0.7) == ("ann  outfit 33%", CYAN)   # (0.8-0.7)/(1-0.7)
    big = FakeFace()
    big.bbox = B(10, 10, 110, 110)                                       # 100 px, recognisable, and matched nobody
    _, notifier = _outfit_run(face=big)
    assert notifier.arrivals == []
    _, notifier = _outfit_run(face=big, gate=FakeGate(None))          # ...even when liveness cannot judge it
    assert notifier.arrivals == []


def test_small_faces_get_no_liveness_verdict():
    from personid.liveness import apply_liveness
    people = [FakePerson(), FakePerson()]
    people[1].face.bbox = B(0, 0, 80, 80)
    verdicts = apply_liveness(np.zeros((100, 100, 3), np.uint8), people, FakeGate(False), None, 60)
    assert [v.live for v in verdicts] == [None, False]


class LatePA(GatedPA):
    """Unrecognised (small face, no match) until `after`, then a live face match."""
    def __init__(self, after):
        super().__init__()
        self.after, self.now = after, 0.0

    def match(self, persons):
        hit = self.now >= self.after
        return [types.SimpleNamespace(person_id="ann" if hit else None, matched_by="face" if hit else None,
                                      similarity=0.7 if hit else None) for _ in persons]


def test_unknown_is_logged_once_with_its_reason_then_recognised_late():
    from personid.cli import process_frame
    from personid.presence import Presence
    cfg, notifier, tracker, pa = frame_cfg(), FakeNotifier(), Tracker(0.3, 2.0), LatePA(after=4.0)
    frame = np.zeros((400, 400, 3), np.uint8)
    for i in range(46):
        pa.now = i * 0.1
        process_frame(pa, FakeGate(True), tracker, Presence(30.0, None), notifier, cfg, frame, pa.now)
    kinds = [e for e, _ in notifier.events]
    assert kinds == ["unknown", "recognised_late"], kinds
    unknown, late = notifier.events[0][1], notifier.events[1][1]
    assert unknown["kind"] == "too far" and "face 20px" in unknown["reason"] and unknown["face_px"] == 20
    assert late["person"] == "ann" and late["matched_by"] == "face" and late["after_s"] >= 4.0


def test_session_file_summary_rename_and_scrub():
    from personid.session import Session, list_sessions, scrub_person, update_session as rename_session
    with tempfile.TemporaryDirectory() as tmp:
        events = Path(tmp)
        a = Session(events, "  kitchen\ntest ", {"people": ["ann", "bob"]})
        b = Session(events, "")                                          # same second: a different id, a default name
        assert a.id != b.id and a.data["name"] == "kitchen test" and b.data["name"]
        a.frame([("ann", "face"), None], [40.0, None])
        a.frame([("ann", "outfit"), None], [80.0, None])
        a.arrival("ann")
        a.departure("ann", 12.4)
        a.unknown_seen("too far")
        rename_session(events, a.id, "Living room")                     # renamed while it runs: finish keeps it
        summary = a.finish("stopped", 2, 19.5)
        assert summary["visits"] == {"ann": {"visits": 1, "seconds": 12}} and summary["unknown"] == {"too far": 1}
        assert summary["named_pct"] == 50 and summary["named_by"] == {"face": 50, "outfit": 50}
        assert summary["median_face_px"] == 40
        saved = [x for x in list_sessions(events) if x["id"] == a.id][0]
        assert saved["name"] == "Living room" and saved["exit"] == "stopped" and saved["ended"]
        for bad in ("../x", "nope"):
            try:
                rename_session(events, bad, "x")
                raise AssertionError("renamed a bad id")
            except FileNotFoundError:
                pass
        assert rename_session(events, a.id, keep=True)["keep"] is True and rename_session(events, a.id)["name"] == "Living room"
        assert scrub_person(events, "ann") == 1
        saved = [x for x in list_sessions(events) if x["id"] == a.id][0]
        assert saved["people"] == ["bob"] and saved["summary"]["visits"] == {}


def test_old_logs_are_purged_after_retention_unless_their_session_is_kept():
    import os
    from personid.session import Session, purge_old, update_session
    with tempfile.TemporaryDirectory() as tmp:
        events, now = Path(tmp), time.time()
        (events / "snapshots").mkdir()
        old, kept, new = Session(events, "old"), Session(events, "kept"), Session(events, "new")
        update_session(events, kept.id, keep=True)
        old_ts = "2000-01-01T00:00:00+00:00"
        lines = [{"ts": old_ts, "event": "arrival", "session": old.id, "snapshot": "a.jpg"},
                 {"ts": old_ts, "event": "arrival", "session": kept.id, "snapshot": "b.jpg"},
                 {"ts": old_ts, "event": "departure"},                                   # from before sessions
                 {"ts": dt_now_iso(), "event": "arrival", "session": new.id, "snapshot": "c.jpg"}]
        (events / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines) + "not json\n")
        for name in ("a.jpg", "b.jpg", "c.jpg", "stray.jpg"):
            (events / "snapshots" / name).write_bytes(b"x")
        for s in (old, kept):
            s.trace_path.write_text("t\n")
        week_ago = now - 8 * 86400
        for path in [old.path, old.trace_path, kept.path, kept.trace_path, *(events / "snapshots").glob("*.jpg")]:
            os.utime(path, (week_ago, week_ago))
        os.utime(events / "snapshots" / "c.jpg", (now, now))
        assert purge_old(events, 0) == 0                                            # 0 days = keep everything
        purge_old(events, 7, now)
        assert sorted(p.name for p in (events / "sessions").iterdir()) == sorted(
            [f"{kept.id}.json", f"{kept.id}.trace.csv", f"{new.id}.json"])
        assert sorted(p.name for p in (events / "snapshots").iterdir()) == ["b.jpg", "c.jpg"]
        left = (events / "events.jsonl").read_text().splitlines()
        assert [json.loads(x).get("session") for x in left[:-1]] == [kept.id, new.id] and left[-1] == "not json"


def dt_now_iso():
    import datetime as dt
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def test_departure_reports_the_visit_length():
    from personid.presence import Presence
    p = Presence(5.0, None)
    p.update({"ann"}, 0.0)
    p.update({"ann"}, 10.0)
    assert p.open_visits() == {"ann": 10.0}
    assert p.update(set(), 16.0) == ([], ["ann"]) and p.last_visit["ann"] == 10.0


def test_events_carry_the_session_and_unknown_snapshots_survive_remove():
    from personid.config import Config, NotifyCfg
    from personid.enroll import remove_person
    from personid.notify import Notifier
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "people" / "ann").mkdir(parents=True)
        n = Notifier(NotifyCfg(), root / "events", session="S1")
        n.unknown(3, np.zeros((20, 20, 3), np.uint8), "too far", resembles="ann")
        n.unknown(4, np.zeros((20, 20, 3), np.uint8), "no face visible")
        n.departure("ann", 61.6)
        n.close()
        lines = [json.loads(x) for x in (root / "events" / "events.jsonl").read_text().splitlines()]
        assert all(x["session"] == "S1" for x in lines) and lines[2]["visit_s"] == 62
        remove_person(Config(people_dir=root / "people", events_dir=root / "events"), "ann", confirmed=True)
        left = [json.loads(x) for x in (root / "events" / "events.jsonl").read_text().splitlines()]
        assert [x["track"] for x in left] == [4]                        # the lookalike and the departure are gone
        assert len(list((root / "events" / "snapshots").glob("*-unknown_*.jpg"))) == 1   # and so is the lookalike's photo
        pushes = []
        n = Notifier(NotifyCfg(topic="t"), root / "events")
        n._push = lambda *a: pushes.append(a)
        n.arrival("ann", 5, "outfit", np.zeros((20, 20, 3), np.uint8))
        n.arrival("ann", 6, "face", np.zeros((20, 20, 3), np.uint8))
        n.close()
        assert len(pushes) == 1                                         # no phone push without a face


def test_a_face_confirmed_track_teaches_its_outfit_from_every_view_but_not_while_overlapped():
    tracker = Tracker(0.3, 2.0)
    me, other = tracker.update([B(0, 0, 100, 300), B(400, 0, 500, 300)], 0.0)
    me.face_t = 0.0
    feature = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    tracker.teach_outfit(me, feature(1, 0), ("liam", "face"), [me, other], 0.0)
    tracker.teach_outfit(me, feature(0, 1), ("liam", "face"), [me, other], 0.2)     # too soon after the last sample
    tracker.teach_outfit(me, feature(1, 0.01), ("liam", "face"), [me, other], 0.6)  # same look again: not kept
    tracker.teach_outfit(me, feature(0, 1), ("liam", "outfit"), [me, other], 1.2)   # only face-confirmed tracks teach
    assert len(tracker.outfits["liam"]) == 1
    other.bbox = B(50, 0, 150, 300)                                                  # someone overlaps: maybe a swap
    tracker.teach_outfit(me, feature(0, 1), ("liam", "face"), [me, other], 1.8)
    assert len(tracker.outfits["liam"]) == 1
    tracker.teach_outfit(me, feature(0, 1), ("liam", "face"), [me], 2.4)             # a back view, alone: learned
    assert len(tracker.outfits["liam"]) == 2
    tracker.teach_outfit(me, feature(1, 1), ("liam", "face"), [me], 9.0)             # face last seen 9 s ago: not trusted
    assert len(tracker.outfits["liam"]) == 2


def test_the_track_average_names_a_face_no_single_frame_could():
    from personid.cli import vote_by_average
    unit = lambda *v: np.array(v, np.float32) / np.linalg.norm(v)  # noqa: E731
    refs = {"liam": np.stack([unit(1, 0, 0)])}
    noisy = [unit(1, 2.2, 0), unit(1, -2.2, 0), unit(1, 0, 2.2), unit(1, 0, -2.2)]   # each about 0.41 alike: under 0.45
    assert all(float(refs["liam"][0] @ f) < 0.45 for f in noisy)
    track = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    track.face_px, track.sharp, track.live_frames = 80.0, 60.0, 1
    sims = [vote_by_average(track, f, None, refs, i * 0.1, 0.45) for i, f in enumerate(noisy)]
    assert sims[1] is None and sims[-1] > 0.9 and track.face_votes["liam"] == 2       # votes from the 3rd face on
    spoofy = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    spoofy.face_px, spoofy.sharp, spoofy.live_frames, spoofy.spoof_frames = 80.0, 60.0, 1, 3
    for i, f in enumerate(noisy):
        vote_by_average(spoofy, f, None, refs, i * 0.1, 0.45)
    assert not spoofy.face_votes                                                       # mostly spoof: never
    never_live = Tracker(0.3, 2.0).update([B(0, 0, 10, 10)], 0.0)[0]
    for f in noisy + [unit(1, 0, 0)]:
        vote_by_average(never_live, f, False, refs, 0.0, 0.45)                          # spoof frames are not pooled
    assert never_live.face_n == 0


def _trace(path, rows):
    import csv
    from personid.cli import TRACE_FIELDS
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in TRACE_FIELDS})


def test_camera_profile_learns_face_floor_and_outfit_line_slowly_and_clamped():
    from personid import profiles
    from personid.config import Config, LivenessCfg
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = []
        for px, sim in ((45, 0.2), (55, 0.3), (75, 0.6), (95, 0.7)):     # faces match from the 70 px band up
            rows += [{"track": 1, "face_px": px, "near_sim": sim}] * 12
        rows += [{"track": 1, "body_sim": 0.70}] * 40                       # walking in, not yet named
        rows += [{"track": 1, "resolved": "liam/face", "body_sim": 0.99}] * 5
        rows += [{"track": 2, "face_px": 45, "near_sim": 0.9}] * 50          # never confirmed: ignored
        _trace(root / "t.csv", rows)
        assert profiles.measure(root / "t.csv", 0.45) == {"face_px": 70, "outfit_similarity": 0.70}
        cfg, path = Config(), root / "p.json"
        new = profiles.learn(path, "cam", root / "t.csv", cfg, 0.45)
        assert new == {"face_px": 62, "outfit_similarity": 0.7, "sessions": 1}   # 60 + (70 - 60) / 4
        _trace(root / "low.csv", [{"track": 1, "resolved": "liam/face"}] + [{"track": 3, "body_sim": 0.3}] * 40
               + [{"track": 3, "resolved": "liam/face"}])
        assert profiles.measure(root / "low.csv", 0.45)["outfit_similarity"] == 0.65   # never below the floor
        tuned, profile = profiles.apply(replace_camera(cfg, "cam"), path)
        assert profile is None                                               # another camera key: untouched
        path.write_text(json.dumps({profiles.camera_key(cfg): new}))
        tuned, profile = profiles.apply(cfg, path)
        assert tuned.liveness.min_face_px == 62 and tuned.display.far_face_px == 62 and profile["sessions"] == 1
        mine = replace_liveness(cfg, LivenessCfg(min_face_px=90))
        assert profiles.apply(mine, path)[0].liveness.min_face_px == 90      # set in config.toml: that wins


def replace_camera(cfg, device):
    from dataclasses import replace
    return replace(cfg, camera=replace(cfg.camera, device=device))


def replace_liveness(cfg, liveness):
    from dataclasses import replace
    return replace(cfg, liveness=liveness)


def test_replay_runs_a_clip_on_its_own_clock_and_reports_who_was_named():
    import contextlib
    import io
    from dataclasses import replace
    from personid import cli
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clip = root / "walk.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (400, 400))
        for _ in range(20):
            writer.write(np.zeros((400, 400, 3), np.uint8))
        writer.release()
        cfg = replace(frame_cfg(), events_dir=root / "events", zoom=replace(frame_cfg().zoom, enabled=False))
        pa = GatedPA()
        pa.close = lambda: None
        sync = types.SimpleNamespace(loaded={"ann": 1}, refs={})
        original = cli.load_engine
        cli.load_engine = lambda cfg, settings_path: (pa, FakeGate(True), sync)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                assert cli.replay(cfg, clip, root / "dashboard.json") == 0
        finally:
            cli.load_engine = original
        text = out.getvalue()
        assert "20 frames, 2.0 s at 10.0 fps" in text and "named ann by face after  0.1 s" in text, text
        saved = json.loads(next((root / "events" / "sessions").glob("*.json")).read_text())
        assert saved["replay"] == "walk.mp4" and saved["frames"] == 20 and saved["camera"]["actual"] == [400, 400]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
