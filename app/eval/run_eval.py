"""Full pipeline eval harness (spec section "Evaluation Harness" / build
step 7) -- runs the REAL FacePipeline (detect -> liveness -> align+embed ->
match) against a labeled test set, not isolated pieces, so per-stage
latency and every metric reflect what actually happens end to end:

- FAR/FRR/EER, from a leave-one-out genuine set (each held-out enrollment
  photo probed against its own identity's multi-shot enrollment) and an
  open-set unenrolled set combining (a) photos of people never enrolled at
  all and (b) real cross-identity impostor probes between enrolled people
- Per-stage p50/p95 latency across every probe frame processed
- A saved ROC (FAR-vs-FRR) plot

Logs everything to MLflow and writes one EvalRun row to the DB per run, so
results are queryable without opening the MLflow UI.

Data layout (same sample_images/ as threshold_sweep.py and eval_alignment.py):
    sample_images/<name>/*.jpg              -- a real enrolled identity,
                                                >=2 photos (any directory
                                                not matching the LFW prefix
                                                below counts as "real" --
                                                currently `yash` and
                                                `other_person`, both really
                                                enrolled in the live system)
    sample_images/lfw_unenrolled_*/*.jpg    -- open-set unenrolled probes,
                                                never enrolled

Every real identity gets its own leave-one-out genuine set AND contributes
real cross-identity impostor probes against every OTHER real identity's
enrollment -- not just against the LFW gallery. Previously this only
covered a single hardcoded `Settings.owner_identity_name`, which silently
mistreated any second real enrolled identity (`other_person`) as an
"unenrolled" open-set probe even though they're actually enrolled in the
live system.

Small-sample caveat still applies exactly as it does in threshold_sweep.py:
this is illustrative on whatever's in sample_images/, not the spec's real
50-500 person enrolled population. Re-run against real data before trusting
these numbers for anything.

Run: python -m app.eval.run_eval
"""

import statistics
import sys
from pathlib import Path
from typing import cast

import cv2
import mlflow
import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_engine
from app.config import get_settings
from app.db.models import EvalRun
from app.db.session import init_db
from app.detection.retinaface_detector import RetinaFaceDetector
from app.embedding.arcface_embedder import ArcFaceEmbedder
from app.embedding.enrollment import enroll_multi_shot
from app.liveness.minifasnet_detector import MiniFASNetLivenessDetector
from app.mask.onnx_mask_detector import OnnxMaskDetector
from app.matching.faiss_index import FaceIndex
from app.pipeline.orchestrator import FacePipeline

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
N_THRESHOLDS = 200


def _load_identity_images(sample_dir: Path) -> dict[str, list[NDArray[np.uint8]]]:
    identities: dict[str, list[NDArray[np.uint8]]] = {}
    for identity_dir in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
        images: list[NDArray[np.uint8]] = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for path in sorted(identity_dir.glob(ext)):
                img = cast(NDArray[np.uint8] | None, cv2.imread(str(path)))
                if img is not None:
                    images.append(img)
        if images:
            identities[identity_dir.name] = images
    return identities


def _percentile_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    sorted_values = sorted(values)
    p95_index = int(round(0.95 * (len(sorted_values) - 1)))
    return {
        "p50_ms": round(statistics.median(sorted_values), 2),
        "p95_ms": round(sorted_values[p95_index], 2),
    }


def _far_frr(genuine: list[float], unenrolled: list[float], threshold: float) -> tuple[float, float]:
    far = sum(1 for s in unenrolled if s >= threshold) / len(unenrolled)
    frr = sum(1 for s in genuine if s < threshold) / len(genuine)
    return far, frr


def _eer(genuine: list[float], unenrolled: list[float]) -> tuple[float, float, float]:
    """Returns (threshold, far, frr) at the point where |FAR - FRR| is smallest."""
    thresholds = np.linspace(-1.0, 1.0, N_THRESHOLDS).tolist()
    fars, frrs = [], []
    for t in thresholds:
        far, frr = _far_frr(genuine, unenrolled, t)
        fars.append(far)
        frrs.append(frr)
    diffs = [abs(f - r) for f, r in zip(fars, frrs, strict=True)]
    idx = int(np.argmin(diffs))
    return thresholds[idx], fars[idx], frrs[idx]


def _plot_roc(
    genuine: list[float], unenrolled: list[float], eer_far: float, eer_frr: float, out_path: Path
) -> None:
    thresholds = np.linspace(-1.0, 1.0, N_THRESHOLDS).tolist()
    fars = [_far_frr(genuine, unenrolled, t)[0] for t in thresholds]
    frrs = [_far_frr(genuine, unenrolled, t)[1] for t in thresholds]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fars, frrs, label="FAR vs FRR")
    ax.scatter([eer_far], [eer_frr], color="red", zorder=5, label="EER operating point")
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("False Reject Rate (FRR)")
    ax.set_title("Full pipeline eval: FAR vs FRR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _is_real_identity(name: str) -> bool:
    """Real enrolled identities vs. the LFW open-set gallery, by naming
    convention -- same `lfw_unenrolled_*` prefix used in
    app/security/adversarial_attack.py. Not `name == Settings.owner_identity_name`
    any more: that silently treated every OTHER real enrolled identity
    (e.g. `other_person`) as an open-set unenrolled probe, which is wrong
    once more than one real person is actually enrolled in the live system.
    """
    return not name.startswith("lfw_unenrolled_")


def main() -> None:
    identities = _load_identity_images(SAMPLE_DIR)
    if len(identities) < 2:
        print(
            f"Need >=2 identity subdirectories under {SAMPLE_DIR}: at least one real identity "
            "to enroll (>=2 photos) and >=1 other identity to use as an open-set unenrolled probe.",
            file=sys.stderr,
        )
        sys.exit(1)

    real_names = sorted(
        name for name in identities if _is_real_identity(name) and len(identities[name]) >= 2
    )
    if not real_names:
        print(
            f"No real identity subdirectory under {SAMPLE_DIR} has >=2 images -- need >=2 to "
            "hold one out per leave-one-out probe. (Directories matching lfw_unenrolled_* are "
            "treated as the open-set gallery, never enrolled.)",
            file=sys.stderr,
        )
        sys.exit(1)

    settings = get_settings()
    detector = RetinaFaceDetector()
    embedder = ArcFaceEmbedder()
    liveness = MiniFASNetLivenessDetector(settings.model_dir)
    mask = OnnxMaskDetector(settings.model_dir)

    latencies: dict[str, list[float]] = {"detect": [], "liveness": [], "embed": [], "match": []}

    def probe(pipeline: FacePipeline, img: NDArray[np.uint8]) -> float | None:
        """Runs the real pipeline on one image, returns the top match score
        against whatever that pipeline's index has enrolled, or None if no
        face found."""
        result = pipeline.process_frame(img)
        for stage, ms in result.stage_latencies_ms.items():
            latencies[stage].append(ms)
        if not result.faces:
            return None
        return result.faces[0].score

    def make_pipeline(index: FaceIndex) -> FacePipeline:
        return FacePipeline(
            detector=detector, liveness=liveness, mask=mask, embedder=embedder, index=index,
            match_threshold=settings.match_threshold,
        )

    def enrolled_vector(images: list[NDArray[np.uint8]]) -> NDArray[np.float32] | None:
        embeddings = []
        for img in images:
            detections = detector.detect(img)
            if detections:
                embeddings.append(embedder.embed(img, detections[0].landmarks))
        return enroll_multi_shot(embeddings) if embeddings else None

    def enroll_one(name: str, images: list[NDArray[np.uint8]]) -> FaceIndex:
        index = FaceIndex(dim=embedder.dim)
        vector = enrolled_vector(images)
        if vector is not None:
            index.add(name, vector)
        return index

    # Each real identity's full-enrollment vector, computed once and reused
    # for every "index containing these real identities" built below.
    full_enrollment: dict[str, NDArray[np.float32]] = {}
    for name in real_names:
        vector = enrolled_vector(identities[name])
        if vector is not None:
            full_enrollment[name] = vector

    def enroll_many(names: list[str]) -> FaceIndex:
        index = FaceIndex(dim=embedder.dim)
        for name in names:
            if name in full_enrollment:
                index.add(name, full_enrollment[name])
        return index

    # Leave-one-out, per real identity: enroll that identity on all-but-one
    # of their own images, probe with the held-out one, repeat for each
    # photo -- every real identity contributes its own genuine probes, not
    # just a single hardcoded owner.
    genuine_scores: list[float] = []
    for name in real_names:
        images = identities[name]
        for held_out_idx in range(len(images)):
            enroll_images = [img for i, img in enumerate(images) if i != held_out_idx]
            index_loo = enroll_one(name, enroll_images)
            if len(index_loo) == 0:
                continue
            score = probe(make_pipeline(index_loo), images[held_out_idx])
            if score is not None:
                genuine_scores.append(score)

    # Open-set unenrolleds: two sources, both testing against the real
    # deployed state (every real identity fully enrolled together in one
    # index, exactly as the live system would have it):
    #   1. LFW photos -- people never enrolled at all.
    #   2. Each real identity's OWN photos probed against an index of every
    #      OTHER real identity (never against their own enrollment) -- a
    #      real cross-identity impostor test between actually-enrolled
    #      people, not just against an external public dataset.
    unenrolled_scores: list[float] = []

    full_index = enroll_many(real_names)
    full_pipeline = make_pipeline(full_index)
    for name, images in identities.items():
        if name in real_names:
            continue
        for img in images:
            score = probe(full_pipeline, img)
            if score is not None:
                unenrolled_scores.append(score)

    for name in real_names:
        others = [n for n in real_names if n != name]
        if not others:
            continue
        others_pipeline = make_pipeline(enroll_many(others))
        for img in identities[name]:
            score = probe(others_pipeline, img)
            if score is not None:
                unenrolled_scores.append(score)

    if not genuine_scores or not unenrolled_scores:
        print("Not enough usable probes (no face detected) -- add clearer sample images.", file=sys.stderr)
        sys.exit(1)

    eer_threshold, eer_far, eer_frr = _eer(genuine_scores, unenrolled_scores)
    # FAR/FRR at the threshold actually deployed (Settings.match_threshold),
    # not just the EER reference point -- this is what the live system's
    # real accept/reject behavior maps to.
    deployed_far, deployed_frr = _far_frr(genuine_scores, unenrolled_scores, settings.match_threshold)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    roc_path = ARTIFACT_DIR / "full_eval_roc_curve.png"
    _plot_roc(genuine_scores, unenrolled_scores, eer_far, eer_frr, roc_path)

    latency_summary = {stage: _percentile_summary(values) for stage, values in latencies.items()}

    mlflow.set_tracking_uri(f"sqlite:///{ARTIFACT_DIR.parent / 'mlflow.db'}")
    mlflow.set_experiment("full_eval")
    with mlflow.start_run() as run:
        mlflow.log_param("real_identities", ",".join(real_names))
        mlflow.log_param("n_genuine_pairs", len(genuine_scores))
        mlflow.log_param("n_unenrolled_pairs", len(unenrolled_scores))
        mlflow.log_param("sample_note", "illustrative small sample, not the spec's real enrolled population")
        mlflow.log_metric("eer_threshold", eer_threshold)
        mlflow.log_metric("far", eer_far)
        mlflow.log_metric("frr", eer_frr)
        mlflow.log_metric("deployed_threshold", settings.match_threshold)
        mlflow.log_metric("deployed_threshold_far", deployed_far)
        mlflow.log_metric("deployed_threshold_frr", deployed_frr)
        for stage, summary in latency_summary.items():
            mlflow.log_metric(f"{stage}_p50_ms", summary["p50_ms"])
            mlflow.log_metric(f"{stage}_p95_ms", summary["p95_ms"])
        mlflow.log_artifact(str(roc_path))
        mlflow_run_id = run.info.run_id

    engine = get_engine()
    init_db(engine)
    session = sessionmaker(bind=engine)()
    try:
        session.add(
            EvalRun(
                mlflow_run_id=mlflow_run_id,
                far=eer_far,
                frr=eer_frr,
                eer_threshold=eer_threshold,
                n_genuine_pairs=len(genuine_scores),
                n_unenrolled_pairs=len(unenrolled_scores),
                deployed_threshold_far=deployed_far,
                deployed_threshold_frr=deployed_frr,
            )
        )
        session.commit()
    finally:
        session.close()

    print(f"Real identities (genuine, and cross-tested against each other): {real_names}")
    print(f"Open-set unenrolled identities (LFW): {[n for n in identities if n not in real_names]}")
    print(f"Genuine probes: {len(genuine_scores)}, unenrolled probes: {len(unenrolled_scores)}")
    print(f"EER -- threshold={eer_threshold:.4f}, FAR={eer_far:.4f}, FRR={eer_frr:.4f}")
    print(
        f"Deployed threshold ({settings.match_threshold:.4f}) -- "
        f"FAR={deployed_far:.4f}, FRR={deployed_frr:.4f}"
    )
    print("Per-stage latency (p50/p95 ms):")
    for stage, summary in latency_summary.items():
        print(f"  {stage}: {summary['p50_ms']}/{summary['p95_ms']}")
    print(f"ROC plot: {roc_path}")
    print(f"MLflow run: {mlflow_run_id}")
    print(
        "\nWARNING: small illustrative sample, not the spec's real 50-500 person enrolled "
        "population. Re-run against real data before trusting these numbers for anything."
    )


if __name__ == "__main__":
    main()
