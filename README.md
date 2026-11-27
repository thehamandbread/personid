# Person ID

A live camera program that recognises specific enrolled people by face, keeps their identity
while they turn away or walk off (body re-identification plus tracking), checks faces with an RGB
liveness model, and can send phone notifications through [ntfy](https://ntfy.sh) when someone
arrives. It has a command line and a local dashboard for choosing the camera, adding people and
launching detection.

Built on [InsightFace](https://github.com/deepinsight/insightface) 2.1 `PersonAnalysis`
(body detection, face recognition, body ReID) and its liveness add-on. The tracker, liveness
trust, outfit naming, sessions, notifications and dashboard are this project's own.

## Requirements

- Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU with CUDA is recommended; CPU works but is slow
- A webcam (1080p or better helps range: faces need about 60 px to be recognised)

## Setup

```bash
./setup.sh                      # creates .venv with the GPU ONNX Runtime and GUI OpenCV
cp config.example.toml config.toml
.venv/bin/python scripts/check_env.py   # checks GPU provider, models, camera
```

Models (`cheetah_s` / `cheetah_l`) download from the InsightFace model zoo on first use.

## Use

```bash
.venv/bin/personid cameras            # list cameras and the config line for each
.venv/bin/personid enroll alex        # guided photo capture into people/alex/
.venv/bin/personid run                # live identification window
.venv/bin/personid dashboard          # control panel: camera, people, launch/stop
.venv/bin/personid --help             # all commands (bench, replay, add-video, check, ...)
```

Settings live in `config.toml`; `config.example.toml` documents every option.

## Privacy

Face photos (`people/`), event logs and snapshots (`events/`), recordings and your local
`config.toml` (which holds the ntfy topic) are git-ignored and never leave your machine.

## Licences

This project's code is under the [MIT License](LICENSE).

The InsightFace pretrained models are licensed for **non-commercial research use only**; read
`~/.insightface/models/<package>/MODEL.LICENSE` before any other use. Bundled fonts are under
their own licences in `personid/dashboard/static/fonts/`.
