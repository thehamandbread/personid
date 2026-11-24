# InsightFace 2.1 PersonAnalysis — API as read from installed source

Source: `.venv/lib/python3.12/site-packages/insightface/app/person_analysis.py` (+ `app/person/`,
`model_zoo/person_package.py`, `addons/liveness.py`). Re-read after any insightface upgrade.

## Construction
`PersonAnalysis(name='cheetah_l', root='~/.insightface', config=PersonConfig(), providers=None)`
- **`providers` defaults to CPU.** Pass `['CUDAExecutionProvider', 'CPUExecutionProvider']` explicitly.
- **Only `CPUExecutionProvider` and `CUDAExecutionProvider` are accepted** (`create_session`
  raises otherwise). TensorRT EP is NOT usable through PersonAnalysis -> Phase 6 must change.
- With CUDA requested, `session.disable_fallback()` + activation check make a silent CPU fallback
  of the whole session impossible; per-node CPU fallback is reported in `diagnostics`
  (`cpu_node_fallback_observed`).
- `prepare()` loads models lazily (also on first `get/register`). Packages download on first use
  from the InsightFace model zoo (`cheetah_s`, `cheetah_l`), sha256-verified.
- `PersonConfig` (frozen dataclass): `face_similarity_threshold=.45`, `reid_similarity_threshold=.85`,
  `face_margin=.05`, `reid_margin=.10`, `face_min_size=20`, `face_registration_min_size=32`,
  `face_min_score=.6`, `face_det_size=0` (640; multiple of 32), `body_det_size=0` (model default;
  multiple of 64), `body_min_size=16`, `body_min_score=.5`, `face_body_margin=.12`,
  `max_body_samples=4`, `reference_capacity=256`, `duplicate_similarity_threshold=.98`, `cpu_threads=4`.

## Methods (all thread-safe via an RLock; references live in memory only)
- `get(image)` -> `list[Person]`. Image = HWC BGR uint8. Boxes in original-image coordinates.
  Runs body detect -> ReID per body -> face detect+recognize on the **whole frame** -> geometric
  face<->body association (face must be >=75% inside a body box and unambiguous). Faces not
  bound to a body come back as `Person(face=...)` with `body_bbox=None`.
- `get_reid(crop)` -> normalized body embedding for an already-cropped person.
- `register(person_id, images, *, body_images=None)` -> `RegistrationResult(person_id, accepted,
  rejected=[{index, kind, reason}])`. Face photos: paths or arrays, **exactly one face each**,
  min face size 32. `person_id`: positive int or non-empty str.
- `match(persons)` -> `list[MatchResult(observation, person_id, matched_by, similarity)]`.
  Read-only. Face evidence first, then body ReID; each needs similarity >= threshold AND margin
  over the runner-up.
- `update(match_results)` -> `UpdateResult(added, replaced, skipped)`. Learns **one body sample**
  per result that was matched **by face** with a valid association. Raises if references changed
  since `match()` (re-match first) or the result is from another instance.
- `remove_person(person_id)`, `clear_references()`, `close()`, context manager.
- **No persistence**: references are rebuilt from `people/<name>/*.jpg` at every start.
- **No tracking**: the tracker (IoU, votes) is ours.

## Types
`Person(body_bbox, det_score, reid_feature, face)`; `Face(bbox, det_score, kps, embedding)`;
all expose `.to_dict()`.

## Liveness (separate addon, not part of PersonAnalysis)
- `insightface.addons.catalog.ensure_addon('liveness')` -> path to `liveness.onnx`
  (1.4 MB, sha256-verified, from github.com/deepinsight/insightface-model-addons).
- `insightface.addons.liveness.Liveness(model_file, providers=[...], threshold=0.8)`.
  `predict(image_bgr, kps5)` -> `{"status": "ok"|"input_rejected", "is_live", "live_score"}`
  (+`reason` when rejected: face too close to the image edge, >30% of the aligned crop out of frame).
  Raises on bad input/alignment failure. We call it per face using `Person.face.kps` — no need
  for `FaceAnalysis`.

## Licensing
Model packages ship a `MODEL.LICENSE` (non-commercial research use per the kickoff). Check it
in `~/.insightface/models/<package>/` before any non-research use.
