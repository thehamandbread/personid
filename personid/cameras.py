"""`personid cameras`: list the cameras Linux knows about and the config line that selects each one reliably."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SYS_ROOT, ID_ROOT = Path("/sys/class/video4linux"), Path("/dev/v4l/by-id")


def list_cameras(sys_root: Path = SYS_ROOT, id_root: Path = ID_ROOT) -> list[dict[str, Any]]:
    """One entry per /dev/videoN that can deliver pictures. Each camera also exposes a metadata-only node
    (sysfs `index` 1); it is skipped. `by_id` is a stable path that survives re-plugging, when udev provides one."""
    by_id: dict[str, str] = {}
    if id_root.is_dir():
        for link in id_root.iterdir():
            by_id[link.resolve().name] = str(link)
    cameras = []
    for node in sorted(sys_root.glob("video*"), key=lambda p: int(p.name.removeprefix("video") or 0)):
        try:
            if (node / "index").read_text().strip() != "0":
                continue
            name = (node / "name").read_text().strip().split(":")[0]
        except OSError:
            continue
        cameras.append({"node": f"/dev/{node.name}", "number": int(node.name.removeprefix("video")), "name": name,
                        "by_id": by_id.get(node.name, "")})
    return cameras


MODE_SIZES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))


def probe_detail(node: str, width: int = 1920, height: int = 1080) -> dict[str, Any]:
    """Open `node` briefly and measure what it actually delivers. (Fails if another program is using it.)
    {ok, error, width, height, fps, grey, modes: [{width, height}] the frame sizes it will really give}."""
    cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
    if not cap.isOpened():
        return {"ok": False, "error": "cannot open (in use by another program?)"}
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        modes: list[dict[str, int]] = []
        for w, h in MODE_SIZES:  # a camera answers with the nearest size it supports; keep each distinct answer once
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            got = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
            if got not in modes and got["width"] > 0:
                modes.append(got)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        last = None
        for _ in range(8):  # warm-up: the first frames arrive late and would make the camera look slow
            ok, frame = cap.read()
            last = frame if ok else last
        frames, t0 = 0, time.monotonic()
        while time.monotonic() - t0 < 1.5:
            ok, frame = cap.read()
            if ok:
                frames, last = frames + 1, frame
        if last is None:
            return {"ok": False, "error": "opens but delivers no frames"}
        grey = float(np.abs(last[..., 0].astype(int) - last[..., 1].astype(int)).mean()) < 2.0
        return {"ok": True, "error": "", "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": round(frames / 1.5), "grey": grey,
                "modes": modes}
    finally:
        cap.release()


def probe(node: str, width: int = 1920, height: int = 1080) -> str:
    d = probe_detail(node, width, height)
    if not d["ok"]:
        return d["error"]
    return f"{d['width']}x{d['height']} at {d['fps']} fps" + (", greyscale (probably an infrared camera)" if d["grey"] else "")


def cameras_json(do_probe: bool) -> list[dict[str, Any]]:
    """Cameras as data for the dashboard. `select` is the camera setting that picks this one reliably: the stable
    by-id path when udev provides one, else the /dev/videoN number."""
    out = []
    for cam in list_cameras():
        entry = {**cam, "select": {"device": cam["by_id"]} if cam["by_id"] else {"index": cam["number"]}}
        entry.update({"probed": do_probe, "ok": None, "error": "", "infrared": False, "modes": [], "fps": None})
        if do_probe:
            d = probe_detail(cam["node"])
            entry.update(ok=d["ok"], error=d.get("error", ""), infrared=bool(d.get("grey")), modes=d.get("modes", []),
                         fps=d.get("fps"))
        out.append(entry)
    return out


def describe(do_probe: bool) -> str:
    cameras = list_cameras()
    if not cameras:
        return "No cameras found under /sys/class/video4linux."
    lines = []
    for cam in cameras:
        lines.append(f"{cam['node']}   {cam['name']}")
        if do_probe:
            lines.append(f"    delivers: {probe(cam['node'])}")
        lines.append("    config.toml:  " + (f'device = "{cam["by_id"]}"' if cam["by_id"] else f"index = {cam['number']}"
                                              "   (no stable path available: this number changes if re-plugged)"))
    return "\n".join(lines)
