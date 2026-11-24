"""personid command line: run, here, enroll, add-video, check, remove, record, bench."""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import LatestFrameCapture
from .config import Config, ConfigError, load_config
from .identity import load_people
from .liveness import LivenessGate, apply_liveness
from .notify import Notifier
from .presence import PRESENCE_FILE, Presence, describe_presence
from .timing import NULL_TIMER, StageTimer
from .tracker import Track, Tracker

log = logging.getLogger("personid")
GREEN, YELLOW, RED = (0, 200, 0), (0, 200, 255), (0, 0, 255)
MAX_CONSECUTIVE_FRAME_ERRORS = 30


def _box(person: Any) -> np.ndarray:
    return person.body_bbox if person.body_bbox is not None else person.face.bbox


def crop_person(frame: np.ndarray, box: np.ndarray, pad: float = 0.15) -> np.ndarray:
    """Crop to one person's box (plus padding) so snapshots never contain bystanders' faces."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return frame[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]


def process_frame(pa: Any, gate: LivenessGate, tracker: Tracker, presence: Presence, notifier: Notifier,
                  cfg: Config, frame: np.ndarray, now: float, timer: StageTimer = NULL_TIMER) -> list[Track]:
    """One frame: detect, liveness-gate, match, update body references, vote, update who is here."""
    with timer.stage("get"):
        persons = pa.get(frame)
    with timer.stage("liveness"):
        verdicts = apply_liveness(frame, persons, gate)  # non-live faces lose their embedding here
    with timer.stage("match"):
        matches = pa.match(persons)
        pa.update([m for m in matches if m.matched_by == "face"])  # only live face matches teach bodies
    with timer.stage("tracker"):
        tracks = tracker.update([_box(p) for p in persons], now)
        visible: dict[str, tuple[Track, str]] = {}  # name -> (track, evidence) for who is recognised this frame
        for track, match, verdict in zip(tracks, matches, verdicts):
            track.observe(verdict, match.matched_by, None if match.person_id is None else str(match.person_id))
            resolved = track.resolve(cfg.tracker.min_face_votes, cfg.tracker.min_body_votes)
            if resolved:
                visible.setdefault(resolved[0], (track, resolved[1]))
        arrived, left = presence.update(set(visible), now)
        for name in arrived:
            track, kind = visible[name]
            notifier.arrival(name, track.id, kind, crop_person(frame, track.bbox), presence.here())
        for name in left:
            notifier.departure(name)
    return tracks


def _draw(frame: np.ndarray, box: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def render(frame: np.ndarray, tracks: list[Track], cfg: Config, fps: float, here: list[str] = ()) -> np.ndarray:
    """Annotated, downscaled preview image (never a full-size 4K window)."""
    preview = frame.copy()
    for track in tracks:
        resolved = track.resolve(cfg.tracker.min_face_votes, cfg.tracker.min_body_votes)
        if resolved:
            _draw(preview, track.bbox, f"{resolved[0]} ({resolved[1]})", GREEN)
        elif track.spoof_frames > track.live_frames:
            _draw(preview, track.bbox, "unverified face", RED)
        else:
            _draw(preview, track.bbox, "unknown", YELLOW)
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


def run(cfg: Config, display: bool) -> int:
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers,
                        config=PersonConfig(**cfg.model.person))
    pa.prepare()
    gate = LivenessGate(cfg.liveness.enabled, cfg.liveness.threshold, cfg.model.providers)
    if not gate.enabled:
        log.warning("liveness is OFF: photos and screens will be accepted as live faces")
    people = load_people(pa, cfg.people_dir)
    if not people:
        log.warning("no enrolled people loaded; everyone will show as unknown")
    tracker = Tracker(cfg.tracker.iou_min, cfg.tracker.max_age_s)
    notifier = Notifier(cfg.notify, cfg.events_dir)
    presence = Presence(cfg.tracker.present_timeout_s, cfg.events_dir / PRESENCE_FILE)
    cap = LatestFrameCapture(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
    frames, errors, t0 = 0, 0, time.perf_counter()
    try:
        while True:
            frame = cap.read(timeout=2.0)
            if frame is None:
                if cap.error:
                    log.error("%s", cap.error)
                    return 1
                log.warning("no camera frame for 2 s")
                continue
            try:
                tracks = process_frame(pa, gate, tracker, presence, notifier, cfg, frame, time.monotonic())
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
        cap.stop()
        presence.stop()
        notifier.close()
        pa.close()
        if display:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="personid")
    parser.add_argument("-c", "--config", default="config.toml", help="TOML config (default: config.toml if present)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="live identification")
    run_p.add_argument("--no-display", action="store_true")
    run_p.add_argument("--camera", type=int, help="override camera.index")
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
    video_p = sub.add_parser("add-video", help="pick sharp, varied photos of a person from a video into people/<name>/")
    video_p.add_argument("name")
    video_p.add_argument("video", type=Path)
    video_p.add_argument("--max-photos", type=int, default=12)
    video_p.add_argument("--every", type=float, default=0.25, help="look at one frame every N seconds")
    video_p.add_argument("--delete-video", action="store_true",
                         help="delete the video afterwards, but only if the extracted photos pass the self-check")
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
        cfg = load_config(path if path.exists() else None)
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
                                 args.delete_video)
        if args.command == "check":
            from .enroll import run_check
            return run_check(cfg, args.name)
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
            cfg = replace(cfg, camera=replace(cfg.camera, index=args.camera))
        return run(cfg, display=cfg.display.enabled and not args.no_display)
    except (ConfigError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
