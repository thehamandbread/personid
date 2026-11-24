"""Plain-assert tests (no pytest needed): .venv/bin/python tests/test_core.py"""
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

from personid.config import ConfigError, load_config
from personid.identity import load_people
from personid.tracker import Tracker

B = lambda *v: np.array(v, np.float32)  # noqa: E731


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


class FakeFace:
    def __init__(self):
        self.embedding, self.kps, self.bbox = np.ones(4, np.float32), np.zeros((5, 2), np.float32), B(10, 10, 30, 30)


class FakePerson:
    def __init__(self, body=B(0, 0, 100, 200)):
        self.face, self.body_bbox = FakeFace(), body


class FakeGate:
    def __init__(self, verdict):
        self.verdict = verdict

    def check(self, image, face):
        return self.verdict


class GatedPA:
    """Matches 'ann' by face only while the face still has an embedding."""
    def __init__(self):
        self.updated = []

    def get(self, frame):
        return [FakePerson()]

    def match(self, persons):
        return [types.SimpleNamespace(person_id="ann" if p.face.embedding is not None else None,
                                      matched_by="face" if p.face.embedding is not None else None)
                for p in persons]

    def update(self, matches):
        self.updated.append(len(matches))


class FakeNotifier:
    def __init__(self):
        self.arrivals, self.departures = [], []

    def arrival(self, name, track_id, matched_by, image, here_now=()):
        self.arrivals.append((name, matched_by, image.shape))

    def departure(self, name):
        self.departures.append(name)


def _run_frames(verdict, n=4):
    from personid.cli import process_frame
    cfg = load_config(None)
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
    for bad in ("../x", "a/b", ".hidden", " ", ""):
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
    cfg = load_config(None)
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
    cfg = load_config(None)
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
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("ann", "empty", ".new"):
            (root / name).mkdir()
        (root / "ann" / "a.jpg").write_bytes(b"x")
        (root / ".new" / "a.jpg").write_bytes(b"x")  # hidden staging folder is never loaded
        pa = FakePA()
        assert load_people(pa, root) == {"ann": 1}
        assert pa.registered == ["ann"]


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
