"""Selected pooled MLP for eight-label ANA recognition from frozen tokens."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

LABELS = ("golgi", "homogeneous", "nucleolar", "nuclear_dot", "centromere",
          "nuclear_membrane_peripheral", "cytoplasm_mitochondria", "speckled_granular_dfs70")
THRESHOLD = .30


def validate_tokens(tokens):
    if len(tokens.shape) != 3 or tuple(tokens.shape[1:]) != (257, 1024) or not len(tokens):
        raise ValueError("Expected nonempty [records,257,1024] frozen features")


class ANAMLP(nn.Module):
    """Checkpoint-compatible selected head: CLS+mean -> 256 ReLU -> eight logits."""
    def __init__(self):
        super().__init__()
        self.register_buffer("pooled_center", torch.zeros(2048))
        self.register_buffer("pooled_scale", torch.ones(2048))
        self.head = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 8))

    @staticmethod
    def pool(tokens):
        validate_tokens(tokens)
        x = tokens.float()
        if not torch.isfinite(x).all() or torch.any(torch.linalg.vector_norm(x, dim=-1) <= 0):
            raise ValueError("Nonfinite or zero token")
        x = F.normalize(x, dim=-1, eps=1e-12)
        return torch.cat([x[:, 0], x[:, 1:].mean(1)], dim=-1)

    def forward(self, tokens):
        z = (self.pool(tokens) - self.pooled_center) / self.pooled_scale
        return self.head(z)

    @torch.no_grad()
    def fit_scaler(self, training_tokens):
        """Fit pooled-coordinate statistics from the training partition only."""
        validate_tokens(training_tokens)
        device = self.pooled_center.device
        total = torch.zeros(2048, dtype=torch.float64, device=device)
        squares = torch.zeros_like(total)
        for start in range(0, len(training_tokens), 64):
            batch = torch.as_tensor(np.array(training_tokens[start:start+64], copy=True), device=device)
            z = self.pool(batch).double()
            total += z.sum(0);squares += z.square().sum(0)
        mean = total / len(training_tokens)
        variance = (squares / len(training_tokens) - mean.square()).clamp_min(0)
        self.pooled_center.copy_(mean.float())
        self.pooled_scale.copy_(torch.where(variance > 1e-12, variance.sqrt(), torch.ones_like(variance)).float())


def fit(training_tokens, training_labels, named_seed=42, device="cpu"):
    """Fixed 22-epoch final refit; caller supplies eligible training data only.

    This does not perform model selection, cross-validation or test scoring.
    Named study seeds 42/43/44 use effective final-refit seeds 59/60/61.
    """
    validate_tokens(training_tokens)
    labels = np.asarray(training_labels)
    if labels.shape != (len(training_tokens), 8) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary [training_records,8] labels")
    if named_seed not in (42, 43, 44):raise ValueError("Study named seeds are 42, 43 and 44")
    seed = named_seed + 17
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ANAMLP().to(device)
    model.fit_scaler(training_tokens)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, 23):
        model.train();order = rng.permutation(len(labels));loss_sum = 0.
        for start in range(0, len(order), 32):
            indices = order[start:start+32]
            x = torch.as_tensor(np.array(training_tokens[indices], copy=True), device=device)
            y = torch.as_tensor(labels[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step();loss_sum += float(loss.detach()) * len(indices)
        history.append({"epoch": epoch, "training_loss": loss_sum / len(labels)})
    return model.eval(), history


def load_checkpoint(path, device="cpu"):
    """Load an authorized study checkpoint; no weights are bundled publicly."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Empty or nonfinite checkpoint")
    model = ANAMLP()
    model.load_state_dict(state, strict=True)
    if torch.any(model.pooled_scale <= 0):raise ValueError("Invalid stored coordinate scale")
    return model.to(device).eval()


@torch.no_grad()
def predict(model, tokens):
    validate_tokens(tokens)
    model.eval();device = next(model.parameters()).device
    outputs = []
    for start in range(0, len(tokens), 64):
        batch = torch.as_tensor(np.array(tokens[start:start+64], copy=True), device=device)
        outputs.append(model(batch).sigmoid().cpu().numpy())
    scores = np.concatenate(outputs)
    return scores, scores >= THRESHOLD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():raise FileExistsError("Output already exists; choose a new prediction file")
    if args.out.suffix != ".npz":raise ValueError("Use an .npz output filename")
    features = np.load(args.features, mmap_mode="r", allow_pickle=False)
    scores, labels = predict(load_checkpoint(args.checkpoint, args.device), features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, scores=scores, predictions=labels, class_names=np.asarray(LABELS))


if __name__ == "__main__":main()
