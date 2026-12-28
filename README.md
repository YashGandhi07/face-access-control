# Face Access Control

[![CI](https://github.com/YashGandhi07/face-access-control/actions/workflows/ci.yml/badge.svg)](https://github.com/YashGandhi07/face-access-control/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Platform](https://img.shields.io/badge/platform-macOS%20(Apple%20Silicon)-lightgrey)

A face-recognition access control system implementing the full pipeline
end to end — **detect → liveness → align → embed → match → decision** —
built and validated against a real camera, not a synthetic benchmark.

All 8 build-order steps are complete: detection, alignment, embedding,
matching, database models, an enroll/verify API, liveness (anti-spoofing),
the live camera pipeline, a full evaluation harness, and a fine-tuning
capability demonstration. Each stage is covered by unit and integration
tests and has been validated against the running API, a live webcam, and
photographs of two real, enrolled individuals. For a detailed record of
design decisions and defects found during development, see
[`ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md).

<p align="center">
  <img src="docs/banner.svg" alt="Face recognition" width="900">
</p>

```mermaid
flowchart LR
    A[Camera frame] --> B[Detect\nRetinaFace]
    B --> C[Liveness\nMiniFASNet]
    C --> D[Align\n5-pt -> 112x112]
    D --> E[Embed\nArcFace]
    E --> F[Match\nFAISS cosine]
    F --> G{Decision}
    G --> H[(AccessLog)]
    G --> I[HUD / API response]
```

Every stage in the diagram above is an independently tested module; none
of the pipeline is mocked or simulated.

| Stage     | Model                          | p50 latency (M5, CPU/CoreML) |
|-----------|---------------------------------|:-----------------------------:|
| Detect    | RetinaFace (InsightFace buffalo_l) | ~34 ms |
| Liveness  | MiniFASNet (Silent-Face-Anti-Spoofing) | ~6 ms |
| Align     | 5-pt similarity transform → 112×112 | <1 ms |
| Embed     | ArcFace (buffalo_l, pretrained) | ~3 ms |
| Match     | FAISS `IndexFlatIP` (cosine) | ~1 ms |
| **Total** | | **~44 ms/face** |

> **Design note — a reverted approach**: an earlier version gated the
> Documents folder itself behind a face check, using `chmod` to lock and
> unlock it directly. It functioned correctly but was reverted after
> identifying a circular dependency: the project's own source resided
> inside the folder being locked, so a failed or interrupted unlock could
> lock the system out of the code required to reverse it.
> `app/pipeline/unlock_documents.py` and `lock_documents.py` remain in the
> repository for reference but are no longer wired into the running
> system — see [Pipeline and the welcome flow](#model-choices-and-why)
> below for the replacement design.

## Contents

- [Scope](#scope)
- [Model choices (and why)](#model-choices-and-why)
- [Full eval harness](#full-eval-harness-step-7)
- [Fine-tuning demo](#fine-tuning-demo-step-8)
- [Running it](#running-it)
- [Known limitations](#known-limitations)
- [Unvalidated assumptions](#unvalidated-assumptions)
- [Roadmap](#roadmap)

## Scope

| | |
|---|---|
| **Enrolled population** | The reference specification targets a 50–500 user population. This deployment is intentionally scoped to exactly **2 real, enrolled identities** (`yash`/`other_person`), with everyone else denied by default. This is a personal access-control system, not an enterprise product, and the scope is stated explicitly rather than implied. |
| **Hardware** | Apple M5, 16GB unified memory, no CUDA — inference runs on ONNX Runtime CPU/CoreML. Results from `app/detection/benchmark.py` are hardware-specific and will differ on other systems. |
| **Camera** | Local webcam at index 0 (`cv2.VideoCapture(0)`), or an RTSP URL via `CAMERA_SOURCE` in `.env`. |

No labeled multi-person dataset is available, so embedding uses pretrained
ArcFace with multi-shot enrollment rather than fine-tuning — see the
fine-tuning section below for the criteria that would justify that
decision differently at scale.

## Model choices (and why)

<details>
<summary><b>Detection — RetinaFace</b> (click to expand)</summary>

RetinaFace (via InsightFace's buffalo_l) was selected over YOLOv8-face
primarily because it provides 5-point facial landmarks natively, which the
alignment stage requires; a face-tuned YOLOv8 does not provide this
without additional work. Benchmarked with `python -m app.detection.benchmark`
on `CoreMLExecutionProvider` (note: the CUDA-oriented `ctx_id>=0` path
silently falls back to plain CPU on Apple Silicon): p50 ~33ms, p95 ~34ms
on 2 sample images. YOLOv8-face has not been benchmarked, as it requires
its own face-tuned checkpoint (`app/detection/README_YOLO_WEIGHTS.md`).
</details>

<details>
<summary><b>Alignment — 5-point similarity transform</b></summary>

A 5-point similarity transform onto the standard 112×112 ArcFace template
(`app/alignment/align.py`). The evaluation is reproducible via
`python -m app.alignment.eval_alignment` (requires
`sample_images/<name>/*.jpg`, at least 2 identities). On a 42-identity
test set (2 real identities + 40 LFW identities as a negative gallery, see
below), alignment improved verification accuracy from 99.89% to 99.98%.
The evaluation feeds the aligned crop directly into `get_feat` without
re-running detection, consistent with InsightFace's own pipeline.
</details>

<details>
<summary><b>Embedding — pretrained ArcFace, no fine-tuning</b></summary>

Pretrained ArcFace (buffalo_l), applied to the same aligned crop
(`app/embedding/arcface_embedder.py`). Enrollment averages multiple shots
of the same identity into a single embedding vector
(`app/embedding/enrollment.py`), per specification.
</details>

<details>
<summary><b>Matching — FAISS cosine similarity, with a measured threshold</b></summary>

FAISS `IndexFlatIP` over normalized embeddings
(`app/matching/faiss_index.py`) — inner product on unit vectors is
equivalent to cosine similarity. `python -m app.matching.threshold_sweep`
sweeps 200 candidate thresholds over genuine and unenrolled pairs, plots
FAR-vs-FRR to `artifacts/roc_curve.png`, and logs results to MLflow
(`mlflow.db`, local SQLite, since MLflow 3.x deprecated the plain
filesystem backend).

No real volunteers beyond the two enrolled identities were available to
build an unenrolled comparison gallery, so 40 identities from LFW (Labeled
Faces in the Wild — a standard public face-verification research dataset)
were used as the unenrolled comparison set, cross-checked against the real
genuine pairs. This yields 105 genuine pairs and 6,111 unenrolled pairs,
exceeding the ~1,000+ minimum the sweep script itself specifies as
necessary for the FAR measurement to be statistically meaningful.

**`Settings.match_threshold = 0.3362` is a derived value, not a default
placeholder.** Three candidate operating points were computed:

| Operating point | Threshold | FAR | FRR |
|---|:---:|:---:|:---:|
| EER (balanced) | 0.1457 | 1.10% | 0.95% |
| Low-FAR target (≤0.1%) | 0.2161 | 0.08% | 0.95% |
| **Zero-FAR (deployed)** | **0.3362** | **0.00%** | 0.95% |

The EER threshold was initially the leading candidate, but validation
identified a defect in that choice: neither of the first two thresholds
rejected the second identity's photo when compared against the first
identity's enrollment (score 0.27, above both thresholds). EER weighs a
false accept and a false reject equally, which is the wrong assumption for
access control. The **zero-FAR operating point** was adopted instead — the
maximum score observed across all 6,111 unenrolled pairs, plus a small
margin — yielding zero measured false accepts at a cost of approximately 1
rejected genuine attempt in 105. The second identity has since been
enrolled under their own identity, so the deployed system now correctly
recognizes them; the LFW pairs remain the permanent "never enrolled"
comparison set that keeps the threshold measurement statistically valid.

**Both enrolled identities verify correctly**: the primary identity's
photo scores 0.83 against its own enrollment; the second identity's photo
scores 0.70 against its own enrollment. Neither is confused with the
other.
</details>

<details>
<summary><b>API / database — FastAPI with encryption at rest</b></summary>

A FastAPI service exposing `/enroll`, `/verify`, `/identities`, `/logs`,
`/health` (`app/api/`, `app/db/`). `/enroll` requires an `X-API-Key` header
matching `Settings.enroll_api_key` (no default, fails startup if unset) --
otherwise anyone with network access to the API could register themselves
as a trusted identity. `/identities`, `/logs` and `/attendance` need the same
key, because they list names and access history. Embeddings are encrypted at rest
(Fernet, `app/db/crypto.py`; the key is read from `Settings.secret_key`
with no default, so a missing key fails startup rather than running
unencrypted). `/verify` is rate-limited (10/min by default) and logs
latency and decision for every request. The FAISS index is held in memory
and rebuilt from the database on startup. Dependencies are injected
(`app/api/deps.py`) so tests do not require real model weights.

**Defect identified and resolved**: `/verify` could previously return
`"granted"` with `matched_name: null`. An empty FAISS index combined with
the prior default `match_threshold=-2.0` made `score (-2.0) >= threshold
(-2.0)` trivially true even with zero enrolled identities, granting access
on an unconfigured system. Resolved by checking `matched_name is None`
first and returning `deny_reason: "no_match"` before the score comparison
executes.

**Re-enrollment**: `/enroll` returns 409 on a duplicate name by default,
as a deliberate safeguard against unintentionally overwriting an existing
enrollment. Passing `update=true` adds an additional enrollment batch to
an existing identity instead — a new `Enrollment` row and a new vector
appended to that identity's FAISS entries. `Identity`/`Enrollment` and the
index already supported multiple enrollment batches per identity; this
path had not previously been exercised. Verification against an earlier
batch continues to function; nothing is deleted or replaced.

**Schema migrations**: managed with Alembic (`migrations/`), reading
`Settings.database_url` directly rather than maintaining a second
hardcoded URL in `alembic.ini`. This closes a previous gap: adding a new
table (`AttendanceLog`) was straightforward with `create_all`, but adding
columns to an existing table (`has_mask`/`mask_score` on `AccessLog`, and
`deployed_threshold_far`/`_frr` on `EvalRun` — see the evaluation harness
section below) previously required a manual `ALTER TABLE` against the
development Postgres instance. `alembic upgrade head` now handles this;
`create_all` (via `init_db`) is retained for fresh or test databases,
where it is safe and avoids requiring a migration step in tests.
</details>

<details>
<summary><b>Liveness — MiniFASNet anti-spoofing</b></summary>

Silent-Face-Anti-Spoofing's MiniFASNet (Apache-2.0,
https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) was adopted
rather than training an anti-spoofing model from scratch, which would
require a substantial labeled dataset of presentation attacks not
available here. The package is not pip-installable, and reimplementing a
pretrained architecture risks subtly altering what the trained weights
represent, so the source was vendored directly (`app/liveness/_vendor/`).
Weights are downloaded automatically on first use (~1.8MB × 2).

**Defect identified and resolved**: the upstream implementation's
`ToTensor` skips the standard `/255` normalization for numpy input, so
supplying `[0,1]`-scaled data — the conventional approach — silently
inverts every prediction. This was identified by testing against the
model's own official sample images and is now a permanent regression test
(`tests/unit/test_liveness.py`). This gate blocks access regardless of
match score and has been verified against a real presentation-attack
sample. It uses the model's own built-in real/fake decision rather than a
self-tuned threshold, since its catch rate on this specific camera has not
yet been measured — see
[Unvalidated assumptions](#unvalidated-assumptions).
</details>

<details>
<summary><b>Pipeline and the welcome flow</b></summary>

**Defect identified and resolved (macOS-specific)**: torch, faiss, and
onnxruntime each bundle their own OpenMP runtime; loading all three in one
process causes a crash (abort or segmentation fault). Resolved with
`KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`, set in
`app/__init__.py` — which Python executes before any submodule of `app` is
imported, so the fix applies regardless of import order rather than
depending on `app.config` specifically being imported first. Mirrored in
`tests/conftest.py` and the `Dockerfile` for entrypoints that do not
import `app` at all.

**Pipeline** (`app/pipeline/`): `FacePipeline` executes
detect → liveness → align+embed → match → decision per frame, recording
per-stage latency. `live_loop.py` is the interactive demonstration —
bounding boxes, a decision overlay, rolling latency statistics, and every
decision logged — requiring a camera and display, so it is run manually.
Validated end to end: enrolling from one photo and verifying against a
different photo of the same identity scored 0.65 (granted); a different
identity's photo against that enrollment scored 0.33 (denied).

**Welcome flow**: when the live loop recognizes the designated owner
specifically (not merely any enrolled identity), it displays a welcome
panel, delivers a spoken greeting (a birthday message or a "last seen"
reference, `app/pipeline/greeting.py`), plays a chime, and opens a
configured folder. This does not use the general match threshold; a
stricter, separate threshold (`sensitive_action_threshold`, default 0.4)
was derived from measured data: static enrollment photos scored
0.65–0.91, while live webcam attempts ranged 0.42–0.73 for the owner
versus 0.31–0.33 for the one unenrolled identity tested. This gate also
requires liveness and an active challenge — observed head movement over
a rolling 3-second window (`app/pipeline/active_liveness.py`), which a
static photo cannot satisfy. `welcome_once.py`'s overall capture window
was extended to 10 seconds to comfortably fit that longer challenge.

**Idle between checks**: following a grant, the session becomes fully
idle — no detection, liveness, or matching runs — and re-checks only on
the next genuine sleep/wake cycle, not on a fixed timer.

**Automated folder visibility**: `app/pipeline/wake_watcher.py` also
subscribes to the macOS wake notification (not a polling timer). On each
wake, it hides `Settings.protected_folder_path` (configured as
`~/Documents`) from Finder before any other action
(`app/pipeline/protected_folder.py`, `chflags hidden`), then runs the same
face, liveness, and active-challenge check described above. If the owner
is recognized, the folder is revealed (`chflags nohidden`) for that
session; otherwise it remains hidden until the next wake. It also runs
once at login, independent of the sleep/wake cycle.

This mechanism should be characterized precisely, since it is easy to
overstate: `chflags hidden` affects only Finder's default visibility
behavior. **It is not an access-control mechanism** — file permissions are
unchanged throughout, and the folder remains fully readable and writable
via Terminal, `open`, Spotlight, or Cmd+Shift+. in Finder, regardless of
recognition state. A stricter implementation was built first
(`app/pipeline/lock_documents.py` / `unlock_documents.py`, using
`chmod 000` to enforce genuine access restriction), but was reverted: it
risked locking the project's own source out of itself if that source ever
resided inside the protected folder, and it produced genuine permission
errors for any other application that touched the folder while locked.
The current design accepts reduced security guarantees in exchange for
eliminating that failure mode entirely. It functions as a demonstration of
the same recognition pipeline applied to folder visibility, not as a
security boundary — the system login remains the actual access control.

**Decision consistency**: the HUD and access logs both use a strict,
owner-only decision function (`policy.py`'s `effective_decision`) rather
than the raw pipeline decision, to avoid displaying an unenrolled or
loosely-matched individual as "granted."

**Sleep/wake handling**: macOS suspends the camera during sleep, so the
first `cap.read()` after waking fails. `live_loop.py` detects this and
retries opening the camera (up to 10 attempts, 3 seconds apart). A
LaunchAgent (`~/Library/LaunchAgents/com.yash.face-access-control.plist`)
additionally restarts the process on any other crash.

**HUD**: viewfinder-style corner brackets that frame the detected face
itself (padded outward), not the corners of the whole camera view, plus a
dense triangulated mesh in the style of MediaPipe Face Mesh. Earlier
versions clipped this mesh to a hard boundary (an ellipse, then an
organic contour), and any hard edge at all read as an artificial oval
blob rather than a face — so the current version has no boundary to clip
to: point density fades smoothly to nothing with distance from center
(a gradient, not a cutoff), leaving no edge anywhere for the eye to read
as a drawn shape. The actual detected 5-point landmarks — left eye, right
eye, nose, left mouth corner, right mouth corner — are marked bright on
top so real detection output stays visually distinct from the decorative
density around it. The name/status/score labels are pinned to the
bottom-left of the frame as a persistent readout rather than floating
above (or moving around with) the face — bottom rather than top, since a
top-pinned label could collide with the data panel depending on where the
face actually is in frame. A technical readout panel beside the face uses
a colon-labeled format (`LABEL:  VALUE`) matching a reference "face scan"
readout style, showing the real number of detected faces this frame
(`NO:`), the actual configured `match_threshold`, the real detected
face-box center position (`POS (X/Y)` — no Z, since nothing in this
pipeline estimates depth), and the current wall-clock time, plus a fill
bar and a 10-dot row both driven by that frame's real match score.
Deliberately excluded: the reference style's GENDER/AGE/ETHNICITY fields
— this system does no demographic classification at all, so those would
be fabricated data, not a real capability being reported. An audible
chime on grant. (An earlier version
also drew a circular
progress ring around the face during the active-liveness challenge; it
was removed.)
</details>

## Full eval harness (step 7)

`app/eval/run_eval.py` runs the actual `FacePipeline` — not raw embedding
cosine distance, but the complete detect → liveness → align+embed → match
path — against a labeled test set built from `sample_images/`:

- **Genuine pairs**: leave-one-out evaluation on every real enrolled
  identity's own photos (both `yash` and `other_person`, not a single
  hardcoded owner — see below)
- **Open-set unenrolled pairs**: two sources, both evaluated against the
  actual deployed state (every real identity enrolled together in one
  index) — the LFW gallery, and each real identity's own photos evaluated
  against an index containing every *other* real identity, providing a
  genuine cross-identity impostor test between actually-enrolled
  individuals, not solely against an external dataset
- **Per-stage latency**: p50/p95 across every frame processed

Results are logged (FAR/FRR/EER/latency, plus an ROC plot) to MLflow, and
one row is written per run to the database (`GET /eval`). Current run: 6
genuine probes, 112 unenrolled probes (108 LFW + 4 real cross-identity),
**EER threshold=0.0553, FAR=33.9%, FRR=33.3%** — substantially worse than
an earlier result from this harness, and a materially more accurate one:
the earlier "FAR=0.0, FRR=0.0" result enrolled only a single identity and
evaluated against LFW alone, so it never tested the pair that matters most
in this deployment — `yash` versus `other_person`, the two identities
genuinely enrolled together in the live system. Once that pair is
included, EER degrades substantially, which is precisely the failure mode
the threshold derivation above (`Settings.match_threshold = 0.3362`) was
designed to address: **at the deployed threshold, FAR remains 0.0% —
unchanged, with no false accepts even against the hardest real pair — at
a cost of FRR=33.3% (2 of 6)**. This FRR figure reflects a small-sample
artifact from only 6 genuine probes rather than evidence that the live
system rejects one in three genuine attempts; the live welcome flow scores
real attempts substantially higher in practice (0.42–0.91) than this
harness's single-frame raw-pipeline probes — see the Pipeline section
above.

## Fine-tuning demo (step 8)

`app/embedding/finetune.py` exists to demonstrate that the fine-tuning
path is functional, not because this deployment requires it — with only
1–2 enrolled identities, the population is well below the specification's
"do not fine-tune under 50 identities" threshold, so the deployed
embedder remains pretrained ArcFace.

buffalo_l's embedder is ONNX-only and cannot be trained further, and the
official ArcFace PyTorch weights are not reliably obtainable, so
`facenet_pytorch`'s InceptionResnetV1 was used instead — a different
architecture, not embedding-compatible with buffalo_l, but sufficient to
demonstrate that the fine-tuning mechanics are backbone-agnostic. All
layers except the final block and a small projection head were frozen
(9% of parameters trainable), and that head plus an ArcMarginProduct loss
head were trained on the available sample set. Loss decreased from 14.5 to
0.0 with 100% training accuracy — a clear indication of overfitting on a
dataset this small, and the reason this checkpoint is not deployed. Logs
to MLflow and saves a loss curve and checkpoint (gitignored, ~110MB).

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# scaffolding + config sanity check
python main.py

# unit tests, lint, type check
pytest tests/unit -v
ruff check .
mypy app

# integration test (real models, temp SQLite DB) -- needs sample_images/<name>/*.jpg
pytest tests/integration -v

# detection benchmark (needs sample_images/*.jpg)
python -m app.detection.benchmark

# alignment eval (needs sample_images/<identity>/*.jpg, >=2 identities)
python -m app.alignment.eval_alignment

# threshold sweep + ROC curve + MLflow logging (same sample_images layout)
python -m app.matching.threshold_sweep

# full pipeline eval harness: FAR/FRR/EER + latency, logged to MLflow +
# one EvalRun DB row (same sample_images layout, needs
# Settings.owner_identity_name's folder to have >=2 images)
python -m app.eval.run_eval

# fine-tuning demo -- NOT used by the deployed embedder, see above
python -m app.embedding.finetune

# adversarial attack + mitigation against the real deployed pipeline
# (needs sample_images/yash + sample_images/other_person or lfw_unenrolled_*)
python -m app.security.adversarial_attack

# postgres, apply migrations, then the API (needs SECRET_KEY set in .env)
docker-compose up postgres
alembic upgrade head
uvicorn app.api.main:app --port 8000
# then: http://localhost:8000/eval, or with the key from .env:
curl -H "X-API-Key: $ENROLL_API_KEY" http://localhost:8000/logs

# after changing app/db/models.py: generate + review + apply a migration
alembic revision --autogenerate -m "describe the change"
alembic upgrade head

# live camera demo -- needs camera access (System Settings > Privacy &
# Security > Camera, granted to whatever runs this) and a display
python -m app.pipeline.live_loop

# auto-start at login (already configured, see below)
launchctl load ~/Library/LaunchAgents/com.yash.face-access-control.plist
launchctl unload ~/Library/LaunchAgents/com.yash.face-access-control.plist  # stop
```

`live_loop.py` starts automatically at every login via that LaunchAgent
(`RunAtLoad` + `KeepAlive`). Logs are written to
`live_loop.log`/`live_loop.err.log` in the project root.

> If a script combining detection, matching, and liveness crashes with an
> OpenMP/libomp error outside of tests or the API, set
> `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1` directly — see the
> Liveness section above.

## Known limitations

- Only 2 real, personally-photographed identities are enrolled; other
  prospective volunteers were unavailable to be photographed for this
  project. The 40 LFW identities fill the unenrolled gallery so the
  FAR/FRR calculation is statistically valid, but they are not
  representative of the population that would encounter a real
  deployment.
- `match_threshold` (0.3362) is a measured value, not an estimate — but
  "zero measured false accepts" is only as strong as what was measured
  against: one real comparison plus 40 LFW faces, not a representative
  population.
- One shared key protects enrolment, names and access history, and `/verify`
  has none. There are no user accounts or roles, and traffic isn't encrypted.
  Keep the API on the loopback address, its default, or put a proxy with TLS
  and authentication in front.
- The scope of exactly 2 enrolled identities is intentional, not an
  incomplete implementation — this is a personal-scale project, not an
  attempt at the specification's 50–500 person target.
- The liveness and mask gates use the models' built-in conservative
  defaults rather than a self-tuned threshold — a deliberate choice, see
  [Unvalidated assumptions](#unvalidated-assumptions).
- `sample_images/` is gitignored intentionally, as it contains photographs
  of real individuals.

## Unvalidated assumptions

The liveness and mask gates are implemented, tested, and actively
enforced, but their effectiveness against an actual attempt to defeat
them, on this specific camera and lighting setup, has not been measured.
This is a deliberate scoping decision, documented explicitly rather than
left implicit:

- **Validated**: MiniFASNet correctly classifies the upstream project's
  own official real/fake sample images (a permanent regression test), and
  `/verify` correctly denies a real presentation-attack sample before the
  match score is evaluated.
- **Not validated**: the actual false-reject/false-accept rate against a
  printed photo, a phone or laptop screen replay, or a video replay
  captured on this project's hardware. The gate relies on the model's
  built-in decision rather than a threshold derived from measured local
  data, unlike `match_threshold`.
- **Rationale for accepting this gap**: the threat model for this
  deployment is two known individuals with no adversary who has a
  meaningful incentive to attempt evasion. A rigorous presentation-attack
  study would represent effort directed at a risk this deployment does not
  actually face.
- **Conditions that would change this assessment**: enrolling an
  individual outside the household, deploying this system in a context
  with meaningful stakes, or observing an actual attempted spoof in the
  `security_event` logs. Any of these would justify revisiting
  `app/liveness/` with a proper measurement study.

## Roadmap

Extensions built on top of the core detect → align → embed → match
pipeline.

### Implemented

- **Attendance tracking**: one row per identity per local calendar day
  (`AttendanceLog`, unique-constrained), recorded automatically on a
  granted `/verify`. `GET /attendance?date=` returns present identities
  (with first-seen time) and absent identities. Requires no additional
  model — a policy layer over data the pipeline already produces.
- **Mask detection** (`app/mask/`): a pretrained MobileNetV2 ONNX
  classifier (MIT-licensed,
  https://github.com/Miura55/deeplearning-face-mask-detection) evaluated
  alongside liveness. A detected mask denies access regardless of match
  score, on the basis that a masked face cannot be reliably verified.
  Consistent with the liveness gate, this has only been validated against
  real unmasked photos to date, not an actual masked face captured on this
  camera.

#### `/verify` decision order

(see `app/api/main.py`'s `verify()`)

```
liveness fails       -> denied / deny_reason: "liveness_failed"
mask detected         -> denied / "mask_detected"
no matched identity   -> denied / "no_match"       (e.g. empty index)
score < threshold     -> denied / "score_below_threshold"
else                   -> granted
```

Every denial is logged as a `security_event`. Verified against a real
spoof sample: MiniFASNet's own official "photo of a photo" demonstration
image is correctly denied with `deny_reason: "liveness_failed"` before the
match score is evaluated.

<details>
<summary><b>Adversarial evaluation against the deployed system</b> (<code>app/security/adversarial_attack.py</code>)</summary>

To assess resilience, two distinct attacks were executed against the
actual deployed system using 17 attackers (the second enrolled identity
plus 15 LFW identities), with results reported regardless of outcome:

| Attack / mitigation | Result |
|---|---|
| **Transfer attack** — iterative FGSM computed against a separate, differentiable surrogate model (the deployed ONNX ArcFace embedder is not differentiable), testing whether the perturbation transfers | **0% success** — the score shift was slightly *negative* even at 4× the epsilon budget, indicating a genuine negative result rather than an insufficiently strong attack |
| **Black-box query attack** — no gradients or surrogate model; greedy random search using only the raw similarity score returned by `/verify` | **41.2% success** (7 of 17 attackers exceeded the threshold, in as few as 62 queries for the weakest case) |
| **Mitigation 1**: JPEG re-compression prior to re-embedding | Success rate reduced to 35.3% — a partial mitigation, not a resolution |
| **Mitigation 2** (deployed): rate-limiting `/verify` to 10/min | This attack requires up to 800 real queries per attacker. Unrestricted, 17 attackers completed 800 queries each in 26.7 seconds in-process (509 queries/sec). Rate-limited, a single attacker requires **80 minutes** for 800 queries — the more effective mitigation, since this attack is fundamentally query-bound |

**Conclusion**: architectural diversity in the embedding model defeated
the gradient-based attack but had no effect on the query-based attack,
since that attack requires only the API's own returned score, not model
gradients. Rate-limiting an endpoint that exposes a raw similarity score
proved more consequential to overall resilience than any property of the
model itself.
</details>

### Planned

- **Emotion detection**: a lightweight classifier applied to the same
  aligned face crop, surfaced on the HUD and optionally logged. Not
  identity-relevant; additive to existing pipeline output.
- **Recognition improvements at scale**: once genuine multi-person
  enrollment data is available, revisit the threshold derivation and
  re-evaluate whether a pretrained-only approach remains appropriate at a
  larger enrolled population — see `ENGINEERING_NOTES.md` for the
  decision criteria.
