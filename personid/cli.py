"""personid command line: run, here, cameras, enroll, add-video, check, remove, record, bench, calibrate-liveness."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import signal
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import LatestFrameCapture
from .config import Config, ConfigError, load_config
from .identity import closest_reference, sharpness
from .liveness import LivenessGate, apply_liveness
from .notify import Notifier
from .presence import PRESENCE_FILE, Presence, describe_presence
from .settings import SETTINGS_FILE, PeopleSync, apply_settings, load_settings
from .timing import NULL_TIMER, StageTimer
from .tracker import Track, Tracker, vet_match
from .zoom import run_second_looks

log = logging.getLogger("personid")
GREEN, CYAN, YELLOW, RED = (0, 200, 0), (255, 200, 0), (0, 200, 255), (0, 0, 255)  # BGR
MAX_CONSECUTIVE_FRAME_ERRORS = 30


def _box(person: Any) -> np.ndarray:
    return person.body_bbox if person.body_bbox is not None else person.face.bbox


def crop_person(frame: np.ndarray, box: np.ndarray, pad: float = 0.15) -> np.ndarray:
    """Crop to one person's box (plus padding) so snapshots never contain bystanders' faces."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return frame[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]


TRACE_FIELDS = ["t", "clock", "track", "body_h", "face_px", "sharp", "verdict", "live_score", "trusted", "kept", "matched_by",
                "similarity", "near", "near_sim", "zoom", "resolved", "face_fresh", "votes"]


def process_frame(pa: Any, gate: LivenessGate, tracker: Tracker, presence: Presence, notifier: Notifier,
                  cfg: Config, frame: np.ndarray, now: float, timer: StageTimer = NULL_TIMER,
                  refs: dict[str, np.ndarray] | None = None, trace: Callable[[dict], None] | None = None) -> list[Track]:
    """One frame: detect, track, liveness-gate, match, update body references, vote, take second looks at
    unconfirmed people, update who is here. `refs` (see identity.load_reference_embeddings) enables the
    closest-person readout; `trace` receives one dict (TRACE_FIELDS) per track per frame for diagnosing misses."""
    with timer.stage("get"):
        persons = pa.get(frame)
    # who each face resembles, measured BEFORE the liveness gate removes the embeddings of non-live faces
    near = [closest_reference(refs, p.face.embedding) if refs and p.face is not None and p.face.embedding is not None
            else None for p in persons]
    with timer.stage("tracker"):
        tracks = tracker.update([_box(p) for p in persons], now)  # needs only boxes, so liveness can use track history
    with timer.stage("liveness"):
        verdicts = apply_liveness(frame, persons, gate, [t.trusted_at(now) for t in tracks])  # untrusted non-live faces lose their embedding
    kept = [p.face is not None and p.face.embedding is not None for p in persons]
    with timer.stage("match"):
        raw = pa.match(persons)
        # only matches on frames that really passed liveness may teach the body model
        pa.update([m for m, v in zip(raw, verdicts) if m.matched_by == "face" and v.live is True])
        matches = [vet_match(m, v.live, t) for m, v, t in zip(raw, verdicts, tracks)]
        for track, person, match, verdict, close in zip(tracks, persons, matches, verdicts, near):
            track.observe(verdict.live, match.matched_by, None if match.person_id is None else str(match.person_id),
                          now, match.similarity, verdict.score)
            track.near_miss = close
            track.face_px = None if person.face is None else float(min(person.face.bbox[2:] - person.face.bbox[:2]))
    with timer.stage("zoom"):
        if cfg.zoom.enabled:
            run_second_looks(pa, gate, frame, now, list(zip(tracks, persons, verdicts, matches, near)), cfg.zoom)
    with timer.stage("presence"):
        visible: dict[str, tuple[Track, str]] = {}  # name -> (track, evidence) for who is recognised this frame
        for track in tracks:
            resolved = track.resolve(cfg.tracker.min_face_votes, cfg.tracker.min_body_votes)
            if resolved:
                visible.setdefault(resolved[0], (track, resolved[1]))
        arrived, left = presence.update(set(visible), now)
        for name in arrived:
            track, kind = visible[name]
            notifier.arrival(name, track.id, kind, crop_person(frame, track.bbox), presence.here())
        for name in left:
            notifier.departure(name)
    if trace is not None:
        for track, person, verdict, match, close, was_kept in zip(tracks, persons, verdicts, matches, near, kept):
            resolved = track.resolve(cfg.tracker.min_face_votes, cfg.tracker.min_body_votes)
            trace({"t": f"{now:.3f}", "clock": time.strftime("%H:%M:%S"), "track": track.id, "body_h": int(person.body_bbox[3] - person.body_bbox[1])
                   if person.body_bbox is not None else "",
                   "face_px": int(min(person.face.bbox[2:] - person.face.bbox[:2])) if person.face is not None else "",
                   "sharp": "" if person.face is None else f"{sharpness(frame, person.face.bbox):.0f}",
                   "verdict": {True: "live", False: "spoof", None: "none"}[verdict.live],
                   "live_score": "" if verdict.score is None else f"{verdict.score:.2f}", "trusted": int(track.trusted_at(now)),
                   "kept": int(was_kept),
                   "matched_by": match.matched_by or "", "similarity": "" if match.similarity is None else f"{match.similarity:.2f}",
                   "near": close[0] if close else "", "near_sim": f"{close[1]:.2f}" if close else "",
                   "zoom": track.last_zoom_result if track.last_zoom == now else "",
                   "resolved": f"{resolved[0]}/{resolved[1]}" if resolved else "", "face_fresh": int(track.face_fresh(now)),
                   "votes": sum(track.face_votes.values())})
    return tracks


def _draw(frame: np.ndarray, box: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    at = (x1, max(15, y1 - 6))
    cv2.putText(frame, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)  # dark outline: readable on any background
    cv2.putText(frame, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def _pct(value: float | None) -> str:
    return "?" if value is None else f"{value * 100:.0f}%"


def _strength(similarity: float | None, threshold: float) -> float | None:
    """How far above its own pass line a match is: 0% = barely accepted, 100% = identical. Raw similarity is not
    comparable across evidence types (a face passes at 0.45, a body only at 0.85)."""
    return None if similarity is None else max(0.0, min(1.0, (similarity - threshold) / (1.0 - threshold)))


def label_for(track: Track, resolved: tuple[str, str] | None, now: float, near_miss_floor: float = 0.30,
              thresholds: tuple[float, float] = (0.45, 0.85), far_face_px: int = 60) -> tuple[str, tuple[int, int, int]]:
    """Text and colour for one box. Green = a face matched right now, cyan = known from the body (or held from
    earlier evidence) with no current face match, red = a face that failed liveness, yellow = unknown.
    Percentages are match strength above the pass line (not probabilities); `thresholds` = (face, body)."""
    face_thr, body_thr = thresholds
    live = f"  live {_pct(track.live_score)}" if track.live_score is not None else ""
    if resolved:
        name = resolved[0]
        if track.face_fresh(now):
            return f"{name}  face {_pct(_strength(track.face_sim, face_thr))}{live}", GREEN
        if track.body_fresh(now):
            return f"{name}  body {_pct(_strength(track.body_sim, body_thr))}{live}", CYAN
        return f"{name}  tracking{live}", CYAN
    if track.spoof_frames > track.live_frames:
        # still red and never counted as here, but name who the body (or an earlier face) looks like
        known = (track.body_votes or track.face_votes).most_common(1)
        who = f"{known[0][0]}  " if known else ""
        return f"{who}unverified face (live {_pct(track.live_score)})", RED
    if track.face_px is not None and track.face_px < far_face_px:
        return f"unknown: too far (face {track.face_px:.0f}px, need {far_face_px}+){live}", YELLOW
    if track.near_miss is not None and track.near_miss[1] >= near_miss_floor:
        return f"unknown ({track.near_miss[0]}: {_pct(min(1.0, track.near_miss[1] / face_thr))} to match){live}", YELLOW
    return f"unknown{live}", YELLOW


def match_thresholds(cfg: Config) -> tuple[float, float]:
    """(face, body) similarity needed for a match: the same values, including overrides, the matcher uses."""
    from insightface.app.person import PersonConfig
    person = PersonConfig(**cfg.model.person)
    return person.face_similarity_threshold, person.reid_similarity_threshold


def render(frame: np.ndarray, tracks: list[Track], cfg: Config, fps: float, here: list[str] = (),
           now: float | None = None) -> np.ndarray:
    """Annotated, downscaled preview image (never a full-size 4K window)."""
    now = time.monotonic() if now is None else now
    thresholds = match_thresholds(cfg)
    preview = frame.copy()
    for track in tracks:
        resolved = track.resolve(cfg.tracker.min_face_votes, cfg.tracker.min_body_votes)
        _draw(preview, track.bbox, *label_for(track, resolved, now, cfg.zoom.near_miss, thresholds, cfg.display.far_face_px))
    cv2.putText(preview, f"{fps:.1f} fps   here: {', '.join(here) or 'nobody'}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
    scale = min(1.0, cfg.display.max_width / preview.shape[1])
    if scale < 1.0:
        preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return preview


def show(preview: np.ndarray, title: str = "personid") -> bool:
    """Display `preview`. Returns False when the user presses q/Esc."""
    cv2.imshow(title, preview)
    return cv2.waitKey(1) & 0xFF not in (ord("q"), 27)


def snapshot(cfg: Config, out: Path) -> int:
    """Save one JPEG from the configured camera (after letting auto-exposure settle). Exit 1 if there is no picture."""
    cap = LatestFrameCapture.from_config(cfg.camera).start()
    try:
        frame = None
        for _ in range(12):  # the first frames of a camera are dark/blurry while exposure and focus settle
            frame = cap.read(timeout=2.0)
            if frame is None and cap.error:
                break
        if frame is None or not cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            log.error("no picture from the camera")
            return 1
        return 0
    finally:
        cap.stop()


def free_path(path: Path) -> Path:
    """`path` if unused, else `name-1.ext`, `name-2.ext`, ... (a trace of a test you cannot repeat must not be lost)."""
    candidate, n = path, 1
    while candidate.exists():
        candidate, n = path.with_name(f"{path.stem}-{n}{path.suffix}"), n + 1
    return candidate


def run(cfg: Config, display: bool, trace_path: Path | None = None, settings_path: Path | None = None) -> int:
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    for sig in (signal.SIGINT, signal.SIGTERM):  # both mean "stop cleanly" (camera restored, presence written), even if we
        signal.signal(sig, signal.default_int_handler)  # were started with SIGINT ignored (e.g. from a background job)
    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers,
                        config=PersonConfig(**cfg.model.person))
    pa.prepare()
    gate = LivenessGate(cfg.liveness.enabled, cfg.liveness.threshold, cfg.model.providers)
    if not gate.enabled:
        log.warning("liveness is OFF: photos and screens will be accepted as live faces")
    sync = PeopleSync(pa, cfg.people_dir, settings_path)  # which people to look for: all, or what the dashboard enabled
    if not sync.initial():
        log.warning("no enabled, enrolled people loaded; everyone will show as unknown")
    refs = sync.refs
    tracker = Tracker(cfg.tracker.iou_min, cfg.tracker.max_age_s)
    notifier = Notifier(cfg.notify, cfg.events_dir)
    presence = Presence(cfg.tracker.present_timeout_s, cfg.events_dir / PRESENCE_FILE)
    cap = LatestFrameCapture.from_config(cfg.camera).start()
    trace_file = trace_writer = None
    if trace_path is not None:  # every per-track decision, one CSV row per frame: for finding out why a frame failed
        trace_path = free_path(trace_path)  # never overwrite an earlier recording
        trace_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        trace_file = trace_path.open("w", newline="", encoding="utf-8", buffering=1)  # line-buffered: a kill keeps the tail
        trace_writer = csv.DictWriter(trace_file, fieldnames=TRACE_FIELDS)
        trace_writer.writeheader()
        log.info("tracing every track decision to %s", trace_path)
    frames, errors, t0, last_poll = 0, 0, time.perf_counter(), 0.0
    try:
        while True:
            if time.monotonic() - last_poll >= 1.0:  # the dashboard may have switched people on/off or added photos
                last_poll = time.monotonic()
                try:
                    added, removed = sync.poll()
                except Exception:  # a problem applying a people change must never stop detection
                    log.exception("could not apply a people change; keeping the current people")
                    added, removed = [], []
                for name in removed:
                    tracker.forget(name)
                    presence.forget(name)
                if added or removed:
                    log.info("people changed: now looking for %s (added %s, removed %s)",
                             ", ".join(sorted(sync.loaded)) or "nobody", added or "-", removed or "-")
            frame = cap.read(timeout=2.0)
            if frame is None:
                if cap.error:
                    log.error("%s", cap.error)
                    return 1
                log.warning("no camera frame for 2 s")
                continue
            try:
                tracks = process_frame(pa, gate, tracker, presence, notifier, cfg, frame, time.monotonic(), refs=refs,
                                      trace=trace_writer.writerow if trace_writer else None)
                errors = 0
            except (RuntimeError, ValueError):
                errors += 1
                log.exception("frame processing failed (%d/%d in a row)", errors, MAX_CONSECUTIVE_FRAME_ERRORS)
                if errors >= MAX_CONSECUTIVE_FRAME_ERRORS:
                    return 1
                continue
            frames += 1
            if display and not show(render(frame, tracks, cfg, frames / (time.perf_counter() - t0),
                                           presence.here())):
                return 0
    except KeyboardInterrupt:
        return 0
    finally:
        log.info("processed %d frames in %.1fs", frames, time.perf_counter() - t0)
        if trace_file is not None:
            trace_file.close()
        cap.stop()
        presence.stop()
        notifier.close()
        pa.close()
        if display:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="personid")
    parser.add_argument("-c", "--config", default="config.toml", help="TOML config (default: config.toml if present)")
    parser.add_argument("--settings", default=SETTINGS_FILE, help="dashboard settings layered over the config (default: dashboard.json)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="live identification")
    run_p.add_argument("--no-display", action="store_true")
    run_p.add_argument("--camera", type=int, help="override camera.index")
    run_p.add_argument("--trace", nargs="?", const="events/trace.csv", type=Path, metavar="CSV",
                       help="log every per-person decision to a CSV (default events/trace.csv) to diagnose misses")
    calib_p = sub.add_parser("calibrate-liveness", help="measure real face vs phone photo and suggest a liveness threshold")
    calib_p.add_argument("--seconds", type=float, default=8.0, help="how long to sample each of the two phases")
    cams_p = sub.add_parser("cameras", help="list cameras and the config line that selects each one")
    cams_p.add_argument("--probe", action="store_true", help="open each camera briefly to see what it delivers (close other apps using it)")
    cams_p.add_argument("--json", action="store_true", help="machine-readable output (used by the dashboard)")
    snap_p = sub.add_parser("snapshot", help="save one frame from the configured camera (used by the dashboard's Test button)")
    snap_p.add_argument("--out", type=Path, required=True)
    dash_p = sub.add_parser("dashboard", help="open the control panel window (upload files, choose camera, launch/quit)")
    dash_p.add_argument("--port", type=int, default=8765)
    dash_p.add_argument("--no-window", action="store_true", help="only print the address; do not open a window")
    sub.add_parser("install-launcher", help="add Person ID to your applications menu (no sudo needed)")
    sub.add_parser("here", help="who is here right now (reads what a running `personid run` publishes)")
    bench_p = sub.add_parser("bench", help="benchmark stages/FPS/GPU health on recorded clips")
    bench_p.add_argument("--clip", action="append", required=True, metavar="N=PATH",
                         help="clip containing N people, e.g. 3=clips/three.mp4 (repeat for 1/3/6)")
    bench_p.add_argument("--resolutions", default="720p,1080p,1440p,2160p")
    bench_p.add_argument("--models", default="cheetah_s,cheetah_l")
    bench_p.add_argument("--liveness", default="on,off", help="comma list of on/off")
    bench_p.add_argument("--seconds", type=float, default=10.0, help="measured seconds per cell")
    bench_p.add_argument("--warmup-seconds", type=float, default=3.0, help="unmeasured warmup per cell")
    bench_p.add_argument("--no-display", action="store_true", help="skip the preview window (omits draw/display)")
    bench_p.add_argument("--out", type=Path, help="markdown report path (default bench_results/bench-<time>.md)")
    record_p = sub.add_parser("record", help="record a camera clip for the benchmark")
    record_p.add_argument("--out", type=Path, required=True, help="e.g. clips/three_people.mp4")
    record_p.add_argument("--seconds", type=float, default=30.0)
    record_p.add_argument("--countdown", type=int, default=5)
    enroll_p = sub.add_parser("enroll", help="guided enrollment of one person (photos go to people/<name>/)")
    enroll_p.add_argument("name")
    enroll_p.add_argument("--replace", action="store_true", help="delete existing photos and redo")
    enroll_p.add_argument("--no-glasses-step", action="store_true")
    enroll_p.add_argument("--per-pose", type=int, help="photos per pose (default from [enroll])")
    check_p = sub.add_parser("check", help="self-check the photos already in people/<name>/ (e.g. uploaded ones)")
    check_p.add_argument("name")
    check_p.add_argument("--json", action="store_true", help="machine-readable output (used by the dashboard)")
    video_p = sub.add_parser("add-video", help="pick sharp, varied photos of a person from a video into people/<name>/")
    video_p.add_argument("name")
    video_p.add_argument("video", type=Path)
    video_p.add_argument("--max-photos", type=int, default=12)
    video_p.add_argument("--every", type=float, default=0.25, help="look at one frame every N seconds")
    video_p.add_argument("--delete-video", action="store_true",
                         help="delete the video afterwards, but only if the extracted photos pass the self-check")
    video_p.add_argument("--json", action="store_true", help="machine-readable output (used by the dashboard)")
    video_p.add_argument("--min-similarity", type=float, help="how alike to your existing photos a face must be "
                         "(default: recognition threshold + 0.10)")
    remove_p = sub.add_parser("remove", help="delete an enrolled person's photos, event snapshots and event log lines")
    remove_p.add_argument("name")
    remove_p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    try:
        path = Path(args.config)
        if not path.exists() and args.config != "config.toml":
            raise ConfigError(f"config file not found: {args.config}")
        settings_path = Path(args.settings)
        cfg = apply_settings(load_config(path if path.exists() else None), load_settings(settings_path))
        if args.command == "cameras":
            from .cameras import cameras_json, describe
            print(json.dumps(cameras_json(args.probe)) if args.json else describe(args.probe))
            return 0
        if args.command == "dashboard":
            from .dashboard.server import serve
            return serve(path if path.exists() else None, settings_path, args.port, window=not args.no_window)
        if args.command == "install-launcher":
            from .dashboard.launcher import install_launcher
            print(f"Installed: {install_launcher(Path.cwd(), path if path.exists() else None)}\nFind \"Person ID\" in your applications menu.")
            return 0
        if args.command == "snapshot":
            return snapshot(cfg, args.out)
        if args.command == "calibrate-liveness":
            from .calibrate import run_calibrate
            return run_calibrate(cfg, args.seconds)
        if args.command == "here":
            text, current = describe_presence(cfg.events_dir / PRESENCE_FILE)
            print(text)
            return 0 if current else 1
        if args.command == "enroll":
            from .enroll import run_enroll
            return run_enroll(cfg, args.name, replace=args.replace,
                              glasses_step=not args.no_glasses_step, per_pose=args.per_pose)
        if args.command == "add-video":
            from .enroll import run_add_video
            return run_add_video(cfg, args.name, args.video, args.max_photos, args.every, args.min_similarity,
                                 args.delete_video, args.json)
        if args.command == "check":
            from .enroll import run_check
            return run_check(cfg, args.name, args.json)
        if args.command == "remove":
            from .enroll import remove_person
            return remove_person(cfg, args.name, args.yes)
        if args.command == "record":
            from .bench import record_clip
            return record_clip(cfg, args.out, args.seconds, args.countdown)
        if args.command == "bench":
            from .bench import parse_clip_args, run_bench
            modes = [m.strip() for m in args.liveness.split(",")]
            if not set(modes) <= {"on", "off"}:
                raise ValueError("--liveness takes on, off or on,off")
            out = args.out or Path("bench_results") / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.md"
            return run_bench(cfg, parse_clip_args(args.clip), [r.strip() for r in args.resolutions.split(",")],
                             [m.strip() for m in args.models.split(",")], [m == "on" for m in modes],
                             args.seconds, args.warmup_seconds, cfg.display.enabled and not args.no_display, out)
        if args.command == "run" and args.camera is not None:
            cfg = replace(cfg, camera=replace(cfg.camera, index=args.camera, device=""))
        return run(cfg, display=cfg.display.enabled and not args.no_display, trace_path=args.trace,
                       settings_path=settings_path)
    except (ConfigError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
