# Face Access Control

[![CI](https://github.com/YashGandhi07/face-access-control/actions/workflows/ci.yml/badge.svg)](https://github.com/YashGandhi07/face-access-control/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Platform](https://img.shields.io/badge/platform-macOS%20(Apple%20Silicon)-lightgrey)

A face-recognition access system that runs on one Mac, from a live camera and through an HTTP API. It finds a face, checks that it is a real person and not a photo, compares it with the enrolled people, and denies everyone else.

It is a personal project for two enrolled people, not a product. The models are pretrained. My work is the pipeline around them, the choice of threshold, the API, and testing how the system can be fooled.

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

## Results

Measured on an Apple M5 with 16 GB, using ONNX Runtime on CPU and CoreML.

| Measurement | Result |
|---|---|
| Time per face, median | about 44 ms: detection 34, liveness 6, embedding 3, matching 1 |
| False accepts at the deployed threshold | 0 of 6,111 pairs of different people |
| False rejects at the deployed threshold | 0.95%, 1 of 105 pairs of the same person |
| Full pipeline, deployed threshold | 0 false accepts in 112 attempts; 2 of 6 genuine attempts rejected |
| Attack with a surrogate model (FGSM) | 0 of 17 attackers succeeded |
| Attack by repeated queries | 7 of 17 attackers succeeded before rate limiting |

These are small samples: two real people, plus 40 people from the public LFW dataset as strangers. Six genuine attempts are too few to estimate a rejection rate.

## Engineering decisions

### A threshold that puts false accepts first

`app/matching/threshold_sweep.py` tries 200 thresholds on the pairs above:

| Operating point | Threshold | False accepts | False rejects |
|---|:---:|:---:|:---:|
| Equal error rate | 0.1457 | 1.10% | 0.95% |
| At most 0.1% false accepts | 0.2161 | 0.08% | 0.95% |
| **No false accepts (deployed)** | **0.3362** | **0.00%** | 0.95% |

The equal error rate is the usual choice, but it treats a stranger let in and a friend turned away as equally bad. It also failed in practice: the second person scored 0.27 against the first person's enrolment and would have been accepted. I deployed the highest score of any pair of strangers plus a small margin.

### Models

- **Detection: RetinaFace** (InsightFace `buffalo_l`). It returns the five facial landmarks that alignment needs, which a face-tuned YOLOv8 does not. YOLOv8 is supported but has not been benchmarked, because it needs separate [weights](app/detection/README_YOLO_WEIGHTS.md).
- **Alignment:** a similarity transform from the five landmarks to the 112×112 ArcFace template. It raised verification accuracy from 99.89% to 99.98% on the 42-person set.
- **Embedding: pretrained ArcFace.** Several photos of a person are averaged into one vector. With two people, fine-tuning would only overfit. `app/embedding/finetune.py` shows this on another backbone: training accuracy reaches 100%, and the checkpoint is not used.
- **Matching: FAISS `IndexFlatIP`** on normalised vectors, which equals cosine similarity.
- **Liveness: MiniFASNet**, from [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) (Apache-2.0). It is not published as a package, so its source is included in `app/liveness/_vendor/`.
- **Mask detection:** a pretrained [MobileNetV2 classifier](https://github.com/Miura55/deeplearning-face-mask-detection) (MIT). A masked face is denied, because it cannot be verified reliably.

### API and storage

FastAPI with PostgreSQL. `/verify` decides in this order, and every denial is logged:

```
liveness fails       -> denied: liveness_failed
mask detected        -> denied: mask_detected
no matched identity  -> denied: no_match
score < threshold    -> denied: score_below_threshold
otherwise            -> granted
```

- Embeddings are encrypted in the database with Fernet. The service does not start without a key.
- `/enroll`, `/identities`, `/logs` and `/attendance` need an API key. `/verify` is limited to 10 requests a minute.
- Enrolling an existing name returns `409` unless `update=true` is sent, which adds photos without deleting the old ones.
- A granted `/verify` also records attendance, once per person and day.
- Alembic manages the schema.

### Live camera

`live_loop.py` shows the camera with the detected face, the decision and the latency. When it recognises the owner, it greets them and opens a chosen folder. That step has its own stricter threshold (0.4) and needs head movement within three seconds, which a still photo does not show.

`wake_watcher.py` can also hide a folder in Finder when the Mac wakes and show it again once the owner is recognised. **This is a demonstration, not protection:** the folder stays readable from Terminal and Spotlight. An earlier version removed the file permissions instead. I took it out because the project's own code was inside that folder, so a failed unlock could have locked away the program needed to undo it.

## Problems solved

- **The liveness model gave inverted answers.** Its code skips the usual division by 255 for NumPy input, so correctly scaled images produced wrong results without an error. Testing with the model's own sample images exposed it, and they are now a regression test.
- **Crashes from three OpenMP runtimes.** PyTorch, FAISS and ONNX Runtime each load their own. `app/__init__.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` before anything else is imported.
- **An empty system granted access.** With nobody enrolled, the placeholder score equalled the old default threshold. A missing match is now denied before scores are compared.
- **A perfect evaluation that tested too little.** The first run enrolled one person and reported no errors. Adding the second enrolled person as an impostor raised the error at the equal-error threshold to about 34%, which confirmed the stricter threshold.

[`ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md) has the longer story.

## Attacking the system

`app/security/adversarial_attack.py` runs two attacks with 17 attackers:

| Attack or defence | Result |
|---|---|
| Iterative FGSM on a surrogate model | 0% succeeded, even with four times the allowed change |
| Random search using the score that `/verify` returns | 41.2% succeeded, the fastest after 62 queries |
| Defence: compress the image again as JPEG | Reduced it to 35.3% |
| Defence: 10 requests a minute (deployed) | 800 queries take 80 minutes instead of seconds |

The second attack needs only the returned score, so a different model would not stop it. Rate limiting makes it slow, not impossible.

## Running it

Python 3.10 or newer. Model weights download on first use.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then set SECRET_KEY and ENROLL_API_KEY

docker-compose up -d postgres
alembic upgrade head
uvicorn app.api.main:app --port 8000
curl -H "X-API-Key: $ENROLL_API_KEY" http://localhost:8000/logs

python -m app.pipeline.live_loop   # live camera; needs camera permission and a display
```

Tests and checks, as in CI:

```bash
ruff check .
mypy app
pytest tests -v                    # tests that need private photos skip themselves
```

The measurements need photos in `sample_images/<name>/`, which are not in the repository:

```bash
python -m app.detection.benchmark            # detection latency
python -m app.alignment.eval_alignment       # accuracy with and without alignment
python -m app.matching.threshold_sweep       # threshold table and ROC curve
python -m app.eval.run_eval                  # full pipeline; also at GET /eval
python -m app.security.adversarial_attack    # the two attacks
python -m app.embedding.finetune             # fine-tuning demonstration
```

Results are logged to MLflow in `mlflow.db`.

## Known limitations

- **Spoofing was not measured on this camera.** Liveness is tested with the model's own real and fake samples. Printed photos, screens and video replays have not been tried here. The mask check has only seen real faces without masks.
- "No false accepts" holds for two people and 40 LFW faces, not for the general population.
- One shared key protects enrolment and history, and `/verify` needs none. There are no user accounts, and traffic is not encrypted. Keep the API on the loopback address, its default, or put a proxy with TLS and authentication in front.
- The thresholds would have to be measured again for more people or another camera.
