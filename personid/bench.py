"""`personid bench` and `personid record`.

bench replays recorded clips through the real pipeline (cli.process_frame) for every combination of
resolution x model x liveness x people-count, times each stage, and logs GPU util/clock/temp/throttle.
Frames are resized to the target resolution; going ABOVE the clip's native size is an upscale, which
measures pipeline cost (resize, detector downscale, drawing) but not real 1440p/4K sensor/USB cost or
the extra face detail a real 4K camera would give. Such rows are marked with '*'.
"""
from __future__ import annotations

import datetime as dt
import itertools
import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import LatestFrameCapture
from .cli import process_frame, render, show
from .config import Config
from .identity import load_people, load_reference_embeddings
from .liveness import LivenessGate
from .presence import Presence
from .timing import StageTimer
from .tracker import Tracker

log = logging.getLogger(__name__)

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "2160p": (3840, 2160)}
STAGES = ["decode", "get", "liveness", "match", "tracker", "zoom", "presence", "draw", "display"]
GPU_FIELDS = "utilization.gpu,clocks.sm,temperature.gpu,power.draw,"
# Newer drivers call it clocks_event_reasons, older ones clocks_throttle_reasons.
GPU_REASON_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")
THROTTLE_BITS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal",
                 0x80: "hw_power_brake"}  # 0x1 idle / 0x2 app-clocks are benign and ignored


def parse_clip_args(values: list[str]) -> dict[int, Path]:
    """['1=a.mp4', '3=b.mp4'] -> {1: Path('a.mp4'), 3: Path('b.mp4')}"""
    clips: dict[int, Path] = {}
    for value in values:
        count, sep, path = value.partition("=")
        if not sep or not count.isdigit() or int(count) < 1 or not path:
            raise ValueError(f"--clip must look like N=path (N = people in the clip), got {value!r}")
        clips[int(count)] = Path(path).expanduser()
    return clips


def stats(values: list[float]) -> tuple[float, float]:
    """(mean, p95)"""
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(np.percentile(array, 95))


class GpuMonitor:
    """Streams `nvidia-smi --loop-ms` in the background; summarize(t0, t1) covers one benchmark cell."""

    def __init__(self, interval_ms: int = 500) -> None:
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float | None, float | None, float | None, float | None, int]] = []
        self._proc: subprocess.Popen | None = None

    @staticmethod
    def parse(line: str) -> tuple[float | None, float | None, float | None, float | None, int] | None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            return None

        def num(text: str) -> float | None:
            try:
                return float(text)
            except ValueError:
                return None  # e.g. "[N/A]"
        try:
            mask = int(parts[4], 16) if parts[4].lower().startswith("0x") else int(parts[4])
        except ValueError:
            mask = 0
        return num(parts[0]), num(parts[1]), num(parts[2]), num(parts[3]), mask

    def start(self) -> None:
        if shutil.which("nvidia-smi") is None:
            log.warning("nvidia-smi not found: no GPU telemetry will be recorded")
            return
        for reasons in GPU_REASON_FIELDS:
            proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={GPU_FIELDS}{reasons}", "--format=csv,noheader,nounits",
                 f"--loop-ms={self.interval_ms}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(1.0)
            if proc.poll() is None:  # still streaming: the field names are valid
                self._proc = proc
                threading.Thread(target=self._read, name="gpu-monitor", daemon=True).start()
                return
            log.warning("nvidia-smi rejected query field %s: %s", reasons, (proc.stderr.read() or "").strip())
        log.warning("GPU telemetry unavailable: GPU columns will show n/a")

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            row = self.parse(line)
            if row is not None:
                self.samples.append((time.monotonic(), *row))

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=5)

    def summarize(self, t0: float, t1: float) -> dict[str, Any] | None:
        rows = [s for s in list(self.samples) if t0 <= s[0] <= t1]
        if not rows:
            return None

        def col(i: int) -> list[float]:
            return [s[i] for s in rows if s[i] is not None]
        mask = 0
        for s in rows:
            mask |= s[5]
        util, sm, temp, power = col(1), col(2), col(3), col(4)
        return {"samples": len(rows),
                "util": float(np.mean(util)) if util else None,
                "sm_mean": float(np.mean(sm)) if sm else None, "sm_min": min(sm) if sm else None,
                "temp_max": max(temp) if temp else None,
                "power": float(np.mean(power)) if power else None,
                "throttle": [name for bit, name in THROTTLE_BITS.items() if mask & bit]}


def fit_frame(frame: np.ndarray, width: int, height: int) -> tuple[np.ndarray, bool]:
    """Scale `frame` to fit inside width x height keeping its aspect ratio, black-padded to exactly that
    size. Returns (frame, upscaled) so stretched or squashed people never reach the detector."""
    src_h, src_w = frame.shape[:2]
    scale = min(width / src_w, height / src_h)
    if (src_w, src_h) == (width, height):
        return frame, False
    new_w, new_h = min(width, round(src_w * scale)), min(height, round(src_h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    padded = cv2.copyMakeBorder(resized, top, height - new_h - top, left, width - new_w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, scale > 1


class ClipSource:
    """Decodes a recorded clip forever (loops at the end)."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open clip {path}")
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> np.ndarray:
        for _ in range(2):
            ok, frame = self.cap.read()
            if ok:
                return frame
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        raise RuntimeError("clip has no readable frames")

    def close(self) -> None:
        self.cap.release()


class NullNotifier:
    """Bench must never push, log events or write snapshots."""

    def arrival(self, *args: Any, **kwargs: Any) -> None:
        pass

    def departure(self, *args: Any, **kwargs: Any) -> None:
        pass


def run_cell(pa: Any, gate: LivenessGate, cfg: Config, clip: Path, size: tuple[int, int], seconds: float,
             warmup_s: float, display: bool, monitor: GpuMonitor,
             refs: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    source = ClipSource(clip)
    try:
        width, height = size
        upscaled = min(width / source.size[0], height / source.size[1]) > 1
        timer, tracker, notifier = StageTimer(), Tracker(cfg.tracker.iou_min, cfg.tracker.max_age_s), NullNotifier()
        presence = Presence(cfg.tracker.present_timeout_s, None)  # no file: the bench publishes nothing

        def next_frame() -> np.ndarray:
            with timer.stage("decode"):  # decode + fit/pad to the target resolution
                frame, _ = fit_frame(source.read(), width, height)
            return frame

        warm_end = time.monotonic() + warmup_s  # time-based: lets GPU clocks and temperature settle
        while True:
            process_frame(pa, gate, tracker, presence, notifier, cfg, next_frame(), time.monotonic(), refs=refs)
            if time.monotonic() >= warm_end:
                break
        timer.clear()
        frame_ms: list[float] = []
        people_seen: list[int] = []
        t_start = time.monotonic()
        while True:
            t0 = time.perf_counter()
            frame = next_frame()
            tracks = process_frame(pa, gate, tracker, presence, notifier, cfg, frame, time.monotonic(), timer, refs)
            if display:
                with timer.stage("draw"):
                    preview = render(frame, tracks, cfg, len(frame_ms) / max(1e-6, time.monotonic() - t_start))
                with timer.stage("display"):
                    show(preview, "personid bench")
            frame_ms.append((time.perf_counter() - t0) * 1000.0)
            people_seen.append(len(tracks))
            t_end = time.monotonic()
            if t_end - t_start >= seconds:
                break
        mean_ms, p95_ms = stats(frame_ms)
        return {"ok": True, "upscaled": upscaled, "frames": len(frame_ms), "fps": len(frame_ms) / (t_end - t_start),
                "frame_mean": mean_ms, "frame_p95": p95_ms, "people_seen": float(np.mean(people_seen)),
                "stages": {name: stats(vals)[0] for name, vals in timer.samples.items()},
                "gpu": monitor.summarize(t_start, t_end)}
    finally:
        source.close()


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_markdown(meta: dict[str, Any], cells: list[dict[str, Any]], skipped: list[str]) -> str:
    out = [f"# personid bench {meta['when']}", ""]
    out += [f"- GPU: {meta['gpu']}", f"- onnxruntime {meta['ort']}, providers {meta['providers']}",
            f"- {meta['seconds']} s measured after {meta['warmup']} s warmup per cell; preview window "
            f"{'ON' if meta['display'] else 'OFF'}",
            f"- clips: {meta['clips']}", f"- enrolled gallery during bench: {meta['gallery']}", ""]
    out += ["## End-to-end", "",
            "| res | model | liveness | people (clip/seen) | FPS | frame ms mean | p95 | GPU util % | SM MHz mean (min) "
            "| temp max C | power W | throttle |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    stage_rows = ["", "## Per-stage mean latency (ms)", "",
                  "| res | model | liveness | people | " + " | ".join(STAGES) + " |",
                  "|---|---|---|---|" + "---|" * len(STAGES)]
    for c in cells:
        res = c["res"] + ("*" if c.get("upscaled") else "")
        key = f"{res} | {c['model']} | {'on' if c['liveness'] else 'off'} | {c['people']}"
        if not c["ok"]:
            out.append(f"| {key} | FAILED: {c['error']} |||||||||")
            continue
        gpu = c["gpu"] or {}
        seen = f"{c['people']}/{c['people_seen']:.1f}" + (" ⚠" if abs(c["people_seen"] - c["people"]) > 0.5 else "")
        throttle = ",".join(gpu.get("throttle", [])) or ("none" if gpu else "n/a")
        out.append(f"| {res} | {c['model']} | {'on' if c['liveness'] else 'off'} | {seen} | {c['fps']:.1f} | "
                   f"{c['frame_mean']:.1f} | {c['frame_p95']:.1f} | {_fmt(gpu.get('util'), 0)} | "
                   f"{_fmt(gpu.get('sm_mean'), 0)} ({_fmt(gpu.get('sm_min'), 0)}) | {_fmt(gpu.get('temp_max'), 0)} | "
                   f"{_fmt(gpu.get('power'), 0)} | {throttle} |")
        stage_rows.append(f"| {key} | " + " | ".join(_fmt(c["stages"].get(s), 2) if s in c["stages"] else "-"
                                                  for s in STAGES) + " |")
    out += stage_rows + ["", "## Notes", "",
                         "- `*` = frames were UPSCALED from the clip's native size (pipeline cost only, not real "
                         "camera/USB cost or extra face detail).",
                         "- `⚠` = the pipeline saw a different number of people than the clip is labelled with.",
                         "- Frames keep their aspect ratio (black padding), so non-16:9 clips are not stretched.",
                         "- Cells run in sequence and the GPU heats up over a run: compare neighbouring rows "
                         "(e.g. liveness on vs off), not the first row against the last.",
                         "- `get` covers body detect + ReID + face detect + face recognition in one call; "
                         "`decode` includes the resize to the target resolution.",
                         "- GPU columns come from nvidia-smi sampled every 500 ms over the measured window; "
                         "`throttle` lists active power/thermal clock-limit reasons seen in that window."]
    out += [f"- not run: {s}" for s in skipped]
    return "\n".join(out) + "\n"


def run_bench(cfg: Config, clips: dict[int, Path], resolutions: list[str], models: list[str],
              liveness_modes: list[bool], seconds: float, warmup_s: float, display: bool,
              out_path: Path | None) -> int:
    import onnxruntime as ort
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    for name in resolutions:
        if name not in RESOLUTIONS:
            raise ValueError(f"unknown resolution {name!r}; choose from {list(RESOLUTIONS)}")
    skipped = [f"{n}-person row(s): clip {p} missing" for n, p in clips.items() if not p.is_file()]
    clips = {n: p for n, p in clips.items() if p.is_file()}
    if not clips:
        raise ValueError("no readable clips; record one with `personid record` and pass --clip N=path")
    plan = list(itertools.product(models, sorted(clips), resolutions, liveness_modes))
    log.info("%d cells x ~%.0f s = about %.0f minutes (plus model load)", len(plan), seconds + warmup_s,
             len(plan) * (seconds + warmup_s) / 60)
    monitor = GpuMonitor()
    monitor.start()
    cells: list[dict[str, Any]] = []
    gallery: dict[str, dict[str, int]] = {}
    try:
        for model in models:
            try:
                pa = PersonAnalysis(name=model, providers=cfg.model.providers,
                                    config=PersonConfig(**cfg.model.person))
                pa.prepare()
                gallery[model] = load_people(pa, cfg.people_dir)
                refs = load_reference_embeddings(pa, cfg.people_dir)
                gates = {m: LivenessGate(m, cfg.liveness.threshold, cfg.model.providers) for m in liveness_modes}
            except (RuntimeError, ValueError, OSError) as exc:
                log.exception("could not load %s", model)
                skipped.append(f"model {model} failed to load: {str(exc)[:100]}")
                continue
            try:
                for _, people, res, mode in (p for p in plan if p[0] == model):
                    label = f"{model} {people}p {res} liveness={'on' if mode else 'off'}"
                    log.info("running %s", label)
                    cell = {"model": model, "people": people, "res": res, "liveness": mode}
                    try:
                        cell.update(run_cell(pa, gates[mode], cfg, clips[people], RESOLUTIONS[res], seconds,
                                             warmup_s, display, monitor, refs))
                    except (RuntimeError, ValueError, cv2.error) as exc:
                        log.exception("cell failed: %s", label)
                        cell.update(ok=False, error=str(exc).splitlines()[0][:80] if str(exc) else type(exc).__name__)
                    cells.append(cell)
            finally:
                pa.close()
    except KeyboardInterrupt:
        log.warning("interrupted: writing the %d cells finished so far", len(cells))
        skipped.append("run interrupted: results are partial")
    finally:
        monitor.stop()
        if display:
            cv2.destroyAllWindows()
    if not any(g for g in gallery.values()):
        skipped.append("enrolled people: none loaded, so match() times use an EMPTY gallery")
    gpu = "unknown"
    if shutil.which("nvidia-smi"):
        probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, check=False)
        gpu = probe.stdout.strip() or gpu
    meta = {"when": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "gpu": gpu, "ort": ort.__version__,
            "providers": cfg.model.providers, "seconds": seconds, "warmup": warmup_s, "display": display,
            "clips": ", ".join(f"{n}p={p}" for n, p in sorted(clips.items())),
            "gallery": "; ".join(f"{m}: {sum(g.values())} photos / {len(g)} people" for m, g in gallery.items())}
    report = format_markdown(meta, cells, skipped)
    print(report)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        log.info("report written to %s", out_path)
    return 0 if cells else 1


def record_clip(cfg: Config, out: Path, seconds: float, countdown: int) -> int:
    """Record `seconds` of camera video to `out` (clips/ is git-ignored; it contains faces)."""
    if out.exists():
        raise RuntimeError(f"{out} already exists; choose another name or delete it")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    log.warning("Recording video of whoever is in view: only record people who have agreed to it.")
    cap = LatestFrameCapture(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
    saved = False
    try:
        for remaining in range(countdown, 0, -1):
            log.info("recording starts in %d ...", remaining)
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                cap.read(timeout=0.5)  # keep draining so the first frame is fresh
        probe: list[np.ndarray] = []
        t0 = time.monotonic()
        while len(probe) < 20:
            frame = cap.read(timeout=2.0)
            if frame is None:
                raise RuntimeError(cap.error or "no frames from camera")
            probe.append(frame)
        fps = len(probe) / (time.monotonic() - t0)  # real delivered fps, so playback speed is right
        height, width = probe[0].shape[:2]
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"cannot open video writer for {out}")
        try:
            for frame in probe:
                writer.write(frame)
            written, end = len(probe), t0 + seconds
            while time.monotonic() < end:
                frame = cap.read(timeout=2.0)
                if frame is None:
                    raise RuntimeError(cap.error or "camera stalled while recording")
                writer.write(frame)
                written += 1
        finally:
            writer.release()
        log.info("saved %d frames (%dx%d, %.1f fps) to %s", written, width, height, fps, out)
        saved = True
        return 0
    except KeyboardInterrupt:
        saved = out.exists()  # the writer is already closed, so an early stop still leaves a complete clip
        log.warning("recording stopped early; %s", f"kept {out}" if saved else "nothing was saved")
        return 0 if saved else 1
    finally:
        cap.stop()
        if not saved and out.exists():  # we refused to start if it existed, so this is our partial file
            out.unlink()
            log.warning("removed incomplete recording %s", out)
