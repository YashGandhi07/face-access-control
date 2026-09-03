import torch

from app.embedding.finetune import ArcMarginProduct


def test_arc_margin_output_shape() -> None:
    head = ArcMarginProduct(in_features=8, out_features=3)
    embeddings = torch.randn(5, 8)
    labels = torch.tensor([0, 1, 2, 0, 1])

    logits = head(embeddings, labels)

    assert logits.shape == (5, 3)


def test_arc_margin_scales_by_s() -> None:
    head = ArcMarginProduct(in_features=8, out_features=3, s=30.0, m=0.0)
    embeddings = torch.randn(4, 8)
    labels = torch.tensor([0, 1, 2, 0])

    logits = head(embeddings, labels)

    # with m=0, logits are exactly s * cosine similarity -- bounded by [-s, s]
    assert torch.all(logits.abs() <= 30.0 + 1e-4)


def test_arc_margin_true_class_logit_reduced_by_margin() -> None:
    # A larger margin makes the true class's logit strictly smaller than
    # with no margin, for the same embeddings/weights -- that's the whole
    # point of ArcFace (it makes correct classification harder during
    # training, which is what produces more separable embeddings).
    torch.manual_seed(0)
    embeddings = torch.randn(4, 16)
    labels = torch.tensor([0, 1, 2, 3])

    head_no_margin = ArcMarginProduct(in_features=16, out_features=4, m=0.0)
    head_with_margin = ArcMarginProduct(in_features=16, out_features=4, m=0.5)
    head_with_margin.weight = head_no_margin.weight  # same weights, isolate margin's effect

    logits_no_margin = head_no_margin(embeddings, labels)
    logits_with_margin = head_with_margin(embeddings, labels)

    true_class_no_margin = logits_no_margin.gather(1, labels.unsqueeze(1))
    true_class_with_margin = logits_with_margin.gather(1, labels.unsqueeze(1))

    assert torch.all(true_class_with_margin < true_class_no_margin)


def test_arc_margin_is_trainable_with_gradient_descent() -> None:
    torch.manual_seed(0)
    head = ArcMarginProduct(in_features=8, out_features=2)
    embeddings = torch.randn(6, 8)
    labels = torch.tensor([0, 1, 0, 1, 0, 1])
    optimizer = torch.optim.Adam(head.parameters(), lr=0.1)

    initial_loss = torch.nn.functional.cross_entropy(head(embeddings, labels), labels).item()
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(embeddings, labels), labels)
        loss.backward()
        optimizer.step()
    final_loss = torch.nn.functional.cross_entropy(head(embeddings, labels), labels).item()

    assert final_loss < initial_loss
