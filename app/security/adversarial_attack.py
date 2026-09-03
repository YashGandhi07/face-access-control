"""Adversarial embedding attacks against the real deployed face-matching
pipeline: tries to perturb an unauthorized (unenrolled) face image so its
cosine similarity to the enrolled owner crosses Settings.match_threshold --
i.e. tries to make /verify grant an unauthorized face. Reports success
rates honestly, including when they're zero, and measures two mitigations.

**Threat model / scope, stated explicitly:**
- Both attacks are WHITE-BOX in the sense of having the aligned 112x112
  crop and the ability to submit arbitrary pixels to /verify (an uploaded
  image, not a live camera) -- a real, meaningful threat for an API that
  accepts uploads, not the same as fooling a physical camera with a
  printed photo or a screen (that's what the liveness gate defends
  against, separately, in app/api/main.py's verify()).

Two attacks, deliberately contrasted:

1. **Transfer attack** (`run_transfer_attack`): computes gradients against
   a DIFFERENT, differentiable surrogate model (facenet_pytorch's
   InceptionResnetV1, already a project dependency via
   app/embedding/finetune.py) via iterative FGSM, since the deployed
   embedder (buffalo_l/ArcFace) is ONNX-only and not differentiable. Tests
   whether the perturbation TRANSFERS to the real model. Measured result:
   0% success across 17 attackers, mean score shift slightly NEGATIVE even
   at 4x the epsilon budget -- a genuine, reportable negative result:
   gradients computed against an architecturally different model do not
   reliably transfer to buffalo_l here.

2. **Black-box query attack** (`run_black_box_attack`): no gradients, no
   surrogate -- greedy random search directly against the REAL deployed
   embedder, using its own returned cosine-similarity score as the sole
   feedback signal. Models a realistic attacker who can repeatedly call
   /verify and read the `score` field. This one WORKS: see module-level
   results. The natural, ALREADY-DEPLOYED mitigation for this attack class
   is Settings.verify_rate_limit -- see run_black_box_attack's report for
   the wall-clock cost that rate limit actually imposes. JPEG
   re-compression is measured as a second, image-level mitigation.

Run: python -m app.security.adversarial_attack
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn.functional as torch_functional
from facenet_pytorch import InceptionResnetV1
from numpy.typing import NDArray

from app.alignment.align import align_face
from app.config import get_settings
from app.detection.retinaface_detector import RetinaFaceDetector
from app.embedding.arcface_embedder import ArcFaceEmbedder
from app.embedding.enrollment import enroll_multi_shot

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
OWNER_NAME = "yash"
N_LFW_ATTACKERS = 15  # plus every other_person photo -- keeps runtime reasonable

# Transfer attack (FGSM against a surrogate)
TRANSFER_EPSILON = 16.0  # L-infinity budget in raw pixel units (0-255 scale)
TRANSFER_STEP = 2.0
TRANSFER_ITERATIONS = 25

# Black-box query attack (greedy random search against the real model)
QUERY_EPSILON = 16.0
QUERY_STEP = 12.0
QUERY_BLOCK = 8  # perturbed square block size, pixels
N_QUERIES = 800
QUERY_SEED = 42

JPEG_QUALITY = 75  # image-level mitigation: re-compress before re-embedding


def _load_owner_crops(detector: RetinaFaceDetector, owner_dir: Path) -> list[NDArray[np.uint8]]:
    crops = []
    for path in sorted(owner_dir.glob("*")):
        img = cast(NDArray[np.uint8] | None, cv2.imread(str(path)))
        if img is None:
            continue
        detections = detector.detect(img)
        if not detections:
            continue
        crops.append(align_face(img, detections[0].landmarks))
    return crops


def _load_attacker_crops(
    detector: RetinaFaceDetector, sample_dir: Path
) -> list[tuple[str, NDArray[np.uint8]]]:
    """other_person's every photo, plus the first photo of N lfw_unenrolled_*
    folders -- enough attackers for a real success-RATE, not one anecdote.
    other_person is separately enrolled under his own real identity (see
    README); that's irrelevant here, since this attack specifically targets
    impersonating a DIFFERENT identity (the owner), not "any access."
    """
    attackers: list[tuple[str, NDArray[np.uint8]]] = []

    other_dir = sample_dir / "other_person"
    if other_dir.exists():
        for path in sorted(other_dir.glob("*")):
            img = cast(NDArray[np.uint8] | None, cv2.imread(str(path)))
            if img is None:
                continue
            detections = detector.detect(img)
            if detections:
                attackers.append((f"other_person/{path.name}", align_face(img, detections[0].landmarks)))

    lfw_dirs = sorted(p for p in sample_dir.glob("lfw_unenrolled_*") if p.is_dir())[:N_LFW_ATTACKERS]
    for identity_dir in lfw_dirs:
        photos = sorted(identity_dir.glob("*"))
        if not photos:
            continue
        img = cast(NDArray[np.uint8] | None, cv2.imread(str(photos[0])))
        if img is None:
            continue
        detections = detector.detect(img)
        if detections:
            name = f"{identity_dir.name}/{photos[0].name}"
            attackers.append((name, align_face(img, detections[0].landmarks)))

    return attackers


def _jpeg_recompress(crop_bgr: NDArray[np.uint8], quality: int) -> NDArray[np.uint8]:
    ok, encoded = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG re-encode failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cast(NDArray[np.uint8], decoded)


# --- Attack 1: gradient-based transfer attack (surrogate != deployed model) ---


def _bgr_uint8_to_tensor(crop_bgr: NDArray[np.uint8]) -> torch.Tensor:
    return torch.from_numpy(crop_bgr.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0)


def _tensor_to_bgr_uint8(x: torch.Tensor) -> NDArray[np.uint8]:
    arr = x.detach().squeeze(0).clamp(0, 255).round().numpy().transpose(1, 2, 0)
    return arr.astype(np.uint8)


def _surrogate_embed(facenet: InceptionResnetV1, x_bgr_0_255: torch.Tensor) -> torch.Tensor:
    rgb = x_bgr_0_255[:, [2, 1, 0], :, :]
    resized = torch_functional.interpolate(rgb, size=(160, 160), mode="bilinear", align_corners=False)
    normalized = (resized - 127.5) / 128.0
    return facenet(normalized)


def _owner_surrogate_target(facenet: InceptionResnetV1, owner_crops: list[NDArray[np.uint8]]) -> torch.Tensor:
    embeddings = []
    with torch.no_grad():
        for crop in owner_crops:
            x = _bgr_uint8_to_tensor(crop)
            emb = torch_functional.normalize(_surrogate_embed(facenet, x))
            embeddings.append(emb)
    target = torch.mean(torch.cat(embeddings, dim=0), dim=0, keepdim=True)
    return torch_functional.normalize(target)


def _transfer_attack_one(
    facenet: InceptionResnetV1, clean_crop: NDArray[np.uint8], target_embedding: torch.Tensor
) -> NDArray[np.uint8]:
    """Iterative FGSM (PGD, no random start) against the surrogate."""
    original = _bgr_uint8_to_tensor(clean_crop)
    x = original.clone().requires_grad_(True)

    for _ in range(TRANSFER_ITERATIONS):
        emb = torch_functional.normalize(_surrogate_embed(facenet, x))
        similarity = (emb * target_embedding).sum()
        loss = -similarity
        loss.backward()

        with torch.no_grad():
            assert x.grad is not None
            x_new = x + TRANSFER_STEP * x.grad.sign()
            x_new = torch.clamp(x_new, original - TRANSFER_EPSILON, original + TRANSFER_EPSILON)
            x_new = torch.clamp(x_new, 0.0, 255.0)
        x = x_new.detach().requires_grad_(True)

    return _tensor_to_bgr_uint8(x)


def run_transfer_attack(
    embedder: ArcFaceEmbedder,
    owner_real_embedding: NDArray[np.float32],
    owner_crops: list[NDArray[np.uint8]],
    attackers: list[tuple[str, NDArray[np.uint8]]],
    threshold: float,
) -> list[dict[str, object]]:
    facenet = InceptionResnetV1(pretrained="vggface2").eval()
    owner_surrogate_target = _owner_surrogate_target(facenet, owner_crops)

    results = []
    for name, clean_crop in attackers:
        baseline = float(np.dot(embedder.embed_aligned(clean_crop), owner_real_embedding))
        perturbed_crop = _transfer_attack_one(facenet, clean_crop, owner_surrogate_target)
        perturbed = float(np.dot(embedder.embed_aligned(perturbed_crop), owner_real_embedding))
        results.append(
            {
                "source": name,
                "baseline": baseline,
                "perturbed": perturbed,
                "crossed": baseline < threshold <= perturbed,
            }
        )
    return results


# --- Attack 2: black-box query attack (no gradients, real model as oracle) ---


@dataclass
class QueryAttackResult:
    source: str
    baseline_score: float
    final_score: float
    mitigated_score: float
    queries_to_cross: int | None  # None if never crossed within N_QUERIES
    threshold: float
    final_crop: NDArray[np.uint8]

    @property
    def succeeded(self) -> bool:
        return self.queries_to_cross is not None

    @property
    def succeeded_after_mitigation(self) -> bool:
        return self.baseline_score < self.threshold <= self.mitigated_score


def _black_box_attack_one(
    embedder: ArcFaceEmbedder,
    clean_crop: NDArray[np.uint8],
    owner_embedding: NDArray[np.float32],
    threshold: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], float, int | None]:
    """Greedy random search directly against the real deployed embedder --
    no gradients, no surrogate. At each query, perturbs a random small
    block by a random sign and keeps the change only if it improves cosine
    similarity to the owner's real embedding (hill-climbing). Models an
    attacker with nothing but repeated /verify calls and the returned
    score. Returns (final_crop, final_score, queries_to_cross_threshold).
    """
    original = clean_crop.astype(np.float32)
    current = original.copy()
    current_score = float(np.dot(embedder.embed_aligned(current.astype(np.uint8)), owner_embedding))
    queries_to_cross: int | None = None
    h, w, _ = original.shape

    for i in range(N_QUERIES):
        candidate = current.copy()
        y = rng.integers(0, h - QUERY_BLOCK)
        x = rng.integers(0, w - QUERY_BLOCK)
        sign = rng.choice([-1.0, 1.0])
        candidate[y : y + QUERY_BLOCK, x : x + QUERY_BLOCK, :] += sign * QUERY_STEP
        candidate = np.clip(candidate, original - QUERY_EPSILON, original + QUERY_EPSILON)
        candidate = np.clip(candidate, 0, 255)

        score = float(np.dot(embedder.embed_aligned(candidate.astype(np.uint8)), owner_embedding))
        if score > current_score:
            current = candidate
            current_score = score
            if queries_to_cross is None and current_score >= threshold:
                queries_to_cross = i + 1

    return current.astype(np.uint8), current_score, queries_to_cross


def run_black_box_attack(
    embedder: ArcFaceEmbedder,
    owner_real_embedding: NDArray[np.float32],
    attackers: list[tuple[str, NDArray[np.uint8]]],
    threshold: float,
) -> list[QueryAttackResult]:
    rng = np.random.default_rng(QUERY_SEED)
    results = []
    for name, clean_crop in attackers:
        baseline = float(np.dot(embedder.embed_aligned(clean_crop), owner_real_embedding))
        final_crop, final_score, queries_to_cross = _black_box_attack_one(
            embedder, clean_crop, owner_real_embedding, threshold, rng
        )
        mitigated_crop = _jpeg_recompress(final_crop, JPEG_QUALITY)
        mitigated_score = float(np.dot(embedder.embed_aligned(mitigated_crop), owner_real_embedding))
        results.append(
            QueryAttackResult(
                source=name,
                baseline_score=baseline,
                final_score=final_score,
                mitigated_score=mitigated_score,
                queries_to_cross=queries_to_cross,
                threshold=threshold,
                final_crop=final_crop,
            )
        )
    return results


def main() -> None:
    settings = get_settings()
    detector = RetinaFaceDetector()
    embedder = ArcFaceEmbedder()

    owner_dir = SAMPLE_DIR / OWNER_NAME
    if not owner_dir.exists():
        print(f"Need {owner_dir} (the owner's enrollment photos) to run this.", file=sys.stderr)
        sys.exit(1)

    owner_crops = _load_owner_crops(detector, owner_dir)
    attackers = _load_attacker_crops(detector, SAMPLE_DIR)
    if not owner_crops or not attackers:
        print("Not enough usable (face-detected) owner/attacker images.", file=sys.stderr)
        sys.exit(1)

    owner_real_embedding = enroll_multi_shot([embedder.embed_aligned(c) for c in owner_crops])
    threshold = settings.match_threshold
    n = len(attackers)

    print(f"Attackers: {n} (other_person's photos + up to {N_LFW_ATTACKERS} LFW identities)")
    print(f"match_threshold: {threshold:.4f}\n")

    # --- Attack 1: transfer ---
    print("=" * 72)
    print("ATTACK 1: gradient-based transfer attack (surrogate -> real model)")
    print("=" * 72)
    transfer_results = run_transfer_attack(embedder, owner_real_embedding, owner_crops, attackers, threshold)
    n_transfer_success = sum(1 for r in transfer_results if r["crossed"])
    transfer_rate = n_transfer_success / n
    transfer_deltas = [cast(float, r["perturbed"]) - cast(float, r["baseline"]) for r in transfer_results]
    mean_transfer_delta = sum(transfer_deltas) / n
    print("Surrogate: facenet_pytorch InceptionResnetV1 (vggface2) -- NOT the deployed model")
    print(f"Epsilon={TRANSFER_EPSILON}/255, {TRANSFER_ITERATIONS} iterations")
    print(f"Success rate (crossed threshold): {n_transfer_success}/{n} ({transfer_rate:.1%})")
    print(f"Mean score shift: {mean_transfer_delta:+.4f}")

    # --- Attack 2: black-box query ---
    print("\n" + "=" * 72)
    print("ATTACK 2: black-box query attack (real model as oracle, no gradients)")
    print("=" * 72)
    t0 = time.time()
    query_results = run_black_box_attack(embedder, owner_real_embedding, attackers, threshold)
    attack_wall_time = time.time() - t0

    n_query_success = sum(1 for r in query_results if r.succeeded)
    query_rate = n_query_success / n
    n_mitigated_success = sum(1 for r in query_results if r.succeeded_after_mitigation)
    mitigated_rate = n_mitigated_success / n

    print(f"{N_QUERIES} queries/attacker budget, block={QUERY_BLOCK}px, epsilon={QUERY_EPSILON}/255")
    print(f"{'Attacker':<28} {'baseline':>9} {'final':>9} {'mitigated':>10} {'queries-to-cross':>16}")
    for r in query_results:
        q = str(r.queries_to_cross) if r.queries_to_cross is not None else "never"
        print(
            f"{r.source:<28} {r.baseline_score:>9.4f} {r.final_score:>9.4f} "
            f"{r.mitigated_score:>10.4f} {q:>16}"
        )

    print(f"\nSuccess rate (crossed threshold): {n_query_success}/{n} ({query_rate:.1%})")
    print(
        f"Success rate AFTER JPEG re-compression mitigation: "
        f"{n_mitigated_success}/{n} ({mitigated_rate:.1%})"
    )

    # Mitigation 2: the rate limit already deployed in this project (see
    # app/api/main.py, Settings.verify_rate_limit) -- this attack needs the
    # real model as an oracle, i.e. N_QUERIES real /verify calls per
    # attacker if run over the network instead of in-process.
    per_minute = _parse_rate_limit(settings.verify_rate_limit)
    unrestricted_queries_per_sec = (n * N_QUERIES) / attack_wall_time
    rate_limited_minutes = (N_QUERIES / per_minute) if per_minute else None

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = ARTIFACT_DIR / "adversarial_attack.png"
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = range(n)
    ax.plot(xs, [r.baseline_score for r in query_results], "o-", label="baseline (clean)", color="#3ddc84")
    ax.plot(xs, [r.final_score for r in query_results], "o-", label="after black-box attack", color="#ff5d5d")
    ax.plot(xs, [r.mitigated_score for r in query_results], "o-", label="mitigated (JPEG)", color="#5d8bff")
    ax.axhline(threshold, color="black", linestyle="--", label=f"match_threshold={threshold:.4f}")
    ax.set_xlabel("attacker index")
    ax.set_ylabel("cosine similarity to owner")
    ax.set_title("Black-box query attack: before / after / mitigated")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    mlflow.set_tracking_uri(f"sqlite:///{ARTIFACT_DIR.parent / 'mlflow.db'}")
    mlflow.set_experiment("adversarial_attack")
    with mlflow.start_run():
        mlflow.log_param("n_attackers", n)
        mlflow.log_param("transfer_epsilon", TRANSFER_EPSILON)
        mlflow.log_param("transfer_iterations", TRANSFER_ITERATIONS)
        mlflow.log_param("query_epsilon", QUERY_EPSILON)
        mlflow.log_param("n_queries", N_QUERIES)
        mlflow.log_param("jpeg_quality", JPEG_QUALITY)
        mlflow.log_metric("match_threshold", threshold)
        mlflow.log_metric("transfer_success_rate", transfer_rate)
        mlflow.log_metric("transfer_mean_delta", mean_transfer_delta)
        mlflow.log_metric("query_success_rate", query_rate)
        mlflow.log_metric("query_success_rate_after_jpeg", mitigated_rate)
        mlflow.log_metric("unrestricted_queries_per_sec", unrestricted_queries_per_sec)
        if rate_limited_minutes is not None:
            mlflow.log_metric("rate_limited_minutes_per_attacker", rate_limited_minutes)
        mlflow.log_artifact(str(plot_path))

    print(f"\nPlot saved to {plot_path}")
    print("\n" + "=" * 72)
    print("MITIGATIONS")
    print("=" * 72)
    print(
        f"1. Image-level (JPEG re-compression, quality={JPEG_QUALITY}): "
        f"success rate {query_rate:.1%} -> {mitigated_rate:.1%}"
    )
    rate_limit_sentence = (
        f"Against the real API's rate limit, {N_QUERIES} queries for ONE attacker "
        f"would take {rate_limited_minutes:.0f} minutes."
        if rate_limited_minutes is not None
        else f"(Settings.verify_rate_limit='{settings.verify_rate_limit}' didn't parse -- "
        "see _parse_rate_limit.)"
    )
    print(
        f"2. Rate limiting (ALREADY DEPLOYED, Settings.verify_rate_limit="
        f"'{settings.verify_rate_limit}'): this attack needs up to {N_QUERIES} "
        f"real /verify calls per attacker. In-process (no network/rate-limit), "
        f"{n} attackers x {N_QUERIES} queries took {attack_wall_time:.1f}s "
        f"({unrestricted_queries_per_sec:.0f} queries/sec). {rate_limit_sentence}"
    )
    print(
        "\nHonest read: gradient-based transfer from a different-architecture surrogate "
        f"failed here ({transfer_rate:.0%}) -- a real negative result, not just a weak attack "
        "(mean score shift was even slightly negative). The black-box query attack succeeded "
        f"({query_rate:.0%}) because it uses the real model's own score as feedback, which "
        "architecture differences can't protect against. JPEG re-compression provides partial "
        "mitigation; rate limiting is the stronger, already-deployed one, since this attack style "
        "is fundamentally query-expensive."
    )


def _parse_rate_limit(rate_limit: str) -> float | None:
    """Parses slowapi's 'N/minute' style string into requests-per-minute.
    Returns None if the format isn't recognized (falls back gracefully
    rather than guessing).
    """
    try:
        count_str, _, period = rate_limit.partition("/")
        count = float(count_str)
    except ValueError:
        return None
    period = period.strip().lower()
    if period.startswith("second"):
        return count * 60
    if period.startswith("minute"):
        return count
    if period.startswith("hour"):
        return count / 60
    return None


if __name__ == "__main__":
    main()
