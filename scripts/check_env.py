"""Phase 0 environment check: GPU provider, model sessions, imshow, camera modes.

Run: .venv/bin/python scripts/check_env.py [--camera 0] [--package cheetah_s] [--no-model]
Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger("check_env")
MODES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]


def check_ort() -> bool:
    providers = ort.get_available_providers()
    log.info("onnxruntime %s from %s, available=%s", ort.__version__, ort.__file__, providers)
    if "CUDAExecutionProvider" not in providers:
        log.error("CUDAExecutionProvider missing (is the CPU onnxruntime wheel installed?)")
        return False
    return True


def check_cv2() -> bool:
    info = cv2.getBuildInformation()
    gui = [ln.strip() for ln in info.splitlines() if ln.strip().startswith(("GUI:", "QT:", "GTK"))]
    log.info("opencv %s %s", cv2.__version__, gui)
    try:
        frame = np.zeros((240, 640, 3), np.uint8)
        cv2.putText(frame, "imshow OK", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow("check_env", frame)
        cv2.waitKey(1500)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error as exc:
        log.error("cv2.imshow failed (headless build or no display): %s", exc)
        return False
    return True


def check_camera(index: int) -> bool:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        log.error("cannot open camera %d", index)
        return False
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    for w, h in MODES:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 30)
        got_w, got_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n, t0 = 0, time.perf_counter()
        while n < 30 and time.perf_counter() - t0 < 3:
            ok, _ = cap.read()
            n += ok
        fps = n / (time.perf_counter() - t0)
        log.info("requested %dx%d -> negotiated %dx%d, measured %.1f fps", w, h, got_w, got_h, fps)
    cap.release()
    return True


def check_models(package: str) -> bool:
    from insightface.addons.catalog import ensure_addon
    from insightface.addons.liveness import Liveness
    from insightface.app import PersonAnalysis

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    pa = PersonAnalysis(name=package, providers=providers)
    t0 = time.perf_counter()
    pa.prepare()  # downloads the package on first run
    log.info("PersonAnalysis(%s) prepared in %.1fs", package, time.perf_counter() - t0)
    ok = True
    sessions = {
        "person_detection": pa.detector.diagnostics,
        "person_reid": pa.reid.diagnostics,
    }
    for name, diag in sessions.items():
        log.info("%s: active=%s node_counts=%s", name, diag["active_providers"],
                 diag["warmup_node_provider_counts"])
        ok &= "CUDAExecutionProvider" in diag["active_providers"]
        if diag["cpu_node_fallback_observed"]:
            log.warning("%s: some nodes ran on CPU", name)
    for name, model in (("face_detection", pa.face_detector), ("face_recognition", pa.face_recognizer)):
        active = model.session.get_providers()
        log.info("%s: active=%s", name, active)
        ok &= "CUDAExecutionProvider" in active
    live = Liveness(ensure_addon("liveness"), providers=providers)
    active = live.session.get_providers()
    log.info("liveness: active=%s", active)
    ok &= "CUDAExecutionProvider" in active

    img = np.zeros((720, 1280, 3), np.uint8)
    t0 = time.perf_counter()
    for _ in range(10):
        pa.get(img)
    log.info("get() on blank 720p: %.1f ms/frame (no GPU claim; see Phase 2 bench)",
             (time.perf_counter() - t0) * 100)
    pa.close()
    return bool(ok)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--package", default="cheetah_l", choices=["cheetah_l", "cheetah_s"])
    parser.add_argument("--no-model", action="store_true", help="skip model download/load")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    results = {"onnxruntime-cuda": check_ort(), "cv2.imshow": check_cv2(),
               "camera": check_camera(args.camera)}
    if not args.no_model:
        results["models-on-gpu"] = check_models(args.package)
    for name, ok in results.items():
        log.info("%-18s %s", name, "PASS" if ok else "FAIL")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
