"""Fine-tuning capability demo, per FACE_DETECTION.md section 3b/3c/3d.

**Decision (spec 3c/3d, documented explicitly as required):** the enrolled
population here is 1-2 people with a handful of photos each -- nowhere near
the spec's own "<50 people = don't fine-tune, it will overfit" cutoff, let
alone the 50-500 target. The deployed embedder
(`app/embedding/arcface_embedder.py`) stays on pretrained ArcFace +
multi-shot enrollment. This script exists to prove the fine-tuning
*capability* is real and correct -- freeze early layers, fine-tune the
last block + a proper ArcFace-margin classification head, log to MLflow --
so it's ready to use if the population ever justifies it, NOT to produce a
checkpoint this project actually deploys. Do not swap
`arcface_embedder.py` to use this output without re-reading this decision.

**Why a different backbone than buffalo_l:** buffalo_l's embedder is only
distributed as an ONNX export (inference-only, not trainable). The
official ArcFace PyTorch training code/weights
(github.com/deepinsight/insightface/tree/master/recognition/arcface_torch)
are only distributed via Baidu/OneDrive links with no reliable
programmatic download. `facenet_pytorch`'s InceptionResnetV1 (pretrained
on VGGFace2, pip-installable, auto-downloads) is a real, trainable
PyTorch face embedding network instead -- architecturally different from
buffalo_l and NOT embedding-space-compatible with it (can't mix the two in
one FAISS index), but the fine-tuning mechanics (freeze/unfreeze, ArcFace
loss, training loop) are the same regardless of backbone, which is what
this demonstrates.

Freezes everything except the last Inception block (`block8`),
`last_linear`, and `last_bn` -- fine-tunes those plus a fresh ArcFace-margin
head sized to the identities found in sample_images/.

Run: python -m app.embedding.finetune
"""

import sys
from pathlib import Path
from typing import cast

import cv2
import mlflow
import numpy as np
import torch
import torch.nn.functional as torch_functional
from facenet_pytorch import InceptionResnetV1
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from torch import nn

from app.alignment.align import align_face
from app.detection.retinaface_detector import RetinaFaceDetector

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
INPUT_SIZE = 160  # InceptionResnetV1's expected input resolution
EMBEDDING_DIM = 512
N_EPOCHS = 40
LEARNING_RATE = 1e-3
UNFROZEN_MODULES = ("block8", "last_linear", "last_bn")


class ArcMarginProduct(nn.Module):
    """Standard ArcFace loss head (Deng et al. 2019): additive angular
    margin penalty on the true class's cosine similarity before softmax
    cross-entropy, applied on top of L2-normalized embeddings and weights.
    """

    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos_theta = torch_functional.linear(
            torch_functional.normalize(embeddings), torch_functional.normalize(self.weight)
        )
        theta = torch.acos(cos_theta.clamp(-1 + 1e-7, 1 - 1e-7))
        target_logits = torch.cos(theta + self.m)
        one_hot = torch_functional.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = one_hot * target_logits + (1 - one_hot) * cos_theta
        return logits * self.s


def _load_identity_images(sample_dir: Path) -> dict[str, list[NDArray[np.uint8]]]:
    identities: dict[str, list[NDArray[np.uint8]]] = {}
    for identity_dir in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
        images: list[NDArray[np.uint8]] = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for path in sorted(identity_dir.glob(ext)):
                img = cast(NDArray[np.uint8] | None, cv2.imread(str(path)))
                if img is not None:
                    images.append(img)
        if len(images) >= 1:
            identities[identity_dir.name] = images
    return identities


def _to_model_input(aligned_bgr: NDArray[np.uint8]) -> torch.Tensor:
    resized = cv2.resize(aligned_bgr, (INPUT_SIZE, INPUT_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    standardized = (rgb - 127.5) / 128.0
    return torch.from_numpy(standardized.transpose(2, 0, 1))


def _freeze_backbone(model: InceptionResnetV1) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(m) for m in UNFROZEN_MODULES)


def main() -> None:
    identities = _load_identity_images(SAMPLE_DIR)
    if len(identities) < 2:
        print(f"Need >=2 identity subdirectories under {SAMPLE_DIR}.", file=sys.stderr)
        sys.exit(1)

    detector = RetinaFaceDetector()
    names = sorted(identities.keys())
    name_to_label = {name: i for i, name in enumerate(names)}

    inputs: list[torch.Tensor] = []
    labels: list[int] = []
    for name, images in identities.items():
        for img in images:
            detections = detector.detect(img)
            if not detections:
                continue
            aligned = align_face(img, detections[0].landmarks)
            inputs.append(_to_model_input(aligned))
            labels.append(name_to_label[name])

    if len(inputs) < len(identities):
        print("Not enough usable (face-detected) images to fine-tune.", file=sys.stderr)
        sys.exit(1)

    x = torch.stack(inputs)
    y = torch.tensor(labels, dtype=torch.long)

    model = InceptionResnetV1(pretrained="vggface2", classify=False)
    _freeze_backbone(model)
    head = ArcMarginProduct(EMBEDDING_DIM, len(names))

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE)

    model.train()
    losses: list[float] = []
    for _epoch in range(N_EPOCHS):
        optimizer.zero_grad()
        embeddings = model(x)
        logits = head(embeddings, y)
        loss = torch_functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    final_accuracy = float((head(model(x), y).argmax(dim=1) == y).float().mean().item())

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    loss_plot_path = ARTIFACT_DIR / "finetune_loss_curve.png"
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses)
    ax.set_xlabel("epoch")
    ax.set_ylabel("ArcFace loss")
    ax.set_title("Fine-tuning loss (demo -- see module docstring)")
    fig.tight_layout()
    fig.savefig(loss_plot_path)
    plt.close(fig)

    checkpoint_path = MODEL_DIR / "finetuned_facenet_demo.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "head_state_dict": head.state_dict(),
            "identity_names": names,
        },
        checkpoint_path,
    )

    mlflow.set_tracking_uri(f"sqlite:///{ARTIFACT_DIR.parent / 'mlflow.db'}")
    mlflow.set_experiment("finetune_demo")
    with mlflow.start_run():
        mlflow.log_param("n_identities", len(names))
        mlflow.log_param("n_images", len(inputs))
        mlflow.log_param("n_epochs", N_EPOCHS)
        mlflow.log_param("unfrozen_modules", ",".join(UNFROZEN_MODULES))
        mlflow.log_param(
            "decision_note",
            "capability demo only -- population far below spec's 50-person fine-tuning threshold",
        )
        mlflow.log_metric("final_loss", losses[-1])
        mlflow.log_metric("final_train_accuracy", final_accuracy)
        mlflow.log_metric("n_trainable_params", n_trainable)
        mlflow.log_metric("n_total_params", n_total)
        mlflow.log_artifact(str(loss_plot_path))

    print(f"Identities: {names}, images used: {len(inputs)}")
    print(f"Trainable params: {n_trainable:,} / {n_total:,} ({100 * n_trainable / n_total:.1f}%)")
    print(f"Final loss: {losses[-1]:.4f}, final train accuracy: {final_accuracy:.4f}")
    print(f"Loss curve: {loss_plot_path}")
    print(f"Checkpoint (demo only, not deployed): {checkpoint_path}")
    print(
        "\nNOTE: this fine-tunes a real ArcFace-margin head on a real (if tiny) dataset, "
        "correctly freezing all but the last block per spec 3b. Per spec 3c, with only "
        f"{len(names)} identities and {len(inputs)} total images -- nowhere near the 50-person "
        "cutoff, let alone the 50-500 target -- this is NOT used by the deployed system. "
        "app/embedding/arcface_embedder.py stays on pretrained ArcFace + multi-shot enrollment. "
        "This exists to prove the capability, not to replace that decision."
    )


if __name__ == "__main__":
    main()
