import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from .settings import DEVICE, MODALITIES, seed_everything
from .graphs import training_graph, normalize_adjacency, query_graph, to_tensor
from .models import MOGONET

def fit_model(train_xs, labels, config, seed, tag="train"):
    seed_everything(seed)
    if config["epochs"] < 1 or config["pretrain_epochs"] < 0:
        raise ValueError("epochs >= 1，pretrain_epochs >= 0")
    raw_graphs = [training_graph(x, config["k_neighbors"]) for x in train_xs]
    xs = [to_tensor(x) for x in train_xs]
    adjacencies = [to_tensor(normalize_adjacency(a)) for a in raw_graphs]
    targets = torch.tensor(labels, dtype=torch.long, device=DEVICE)
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("training set must contain at least one sample from each class")
    weights = to_tensor(len(labels) / (2.0 * counts)) if config["class_weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = MOGONET([x.shape[1] for x in train_xs], config).to(DEVICE)
    history = []
    for stage, epochs in (("pretrain", config["pretrain_epochs"]), ("joint", config["epochs"])):
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                     weight_decay=config["weight_decay"])
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            fused, branches = model(xs, adjacencies)
            branch_loss = torch.stack([criterion(b, targets) for b in branches]).mean()
            fused_loss = criterion(fused, targets)
            loss = branch_loss if stage == "pretrain" else fused_loss + config["branch_loss_weight"] * branch_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: loss is not finite at stage {stage} epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            row = {"run": tag, "stage": stage, "epoch": epoch, "loss": float(loss.detach().cpu()),
                   "branch_loss": float(branch_loss.detach().cpu()),
                   "vcdn_loss": float(fused_loss.detach().cpu())}
            history.append(row)
            if epoch == 1 or epoch == epochs or epoch % config["log_every"] == 0:
                print(f"{tag} | {stage} {epoch}/{epochs} | loss={row['loss']:.4f}", flush=True)
    model.eval()
    return model, raw_graphs, history

@torch.inference_mode()
def predict_individual(model, train_xs, raw_graphs, query_xs, k):
    if not (len(train_xs) == len(raw_graphs) == len(query_xs) == len(MODALITIES)):
        raise ValueError("training and query sets must have the same number of modalities")
    n_query = len(query_xs[0])
    if any(len(x) != n_query for x in query_xs):
        raise ValueError("testing modalities have different numbers of samples")
    if n_query == 0:
        return np.empty((0, 2), dtype=np.float32)
    model.eval()
    model_device = next(model.parameters()).device
    buffers = [torch.empty((len(x) + 1, x.shape[1]), device=model_device) for x in train_xs]
    for buffer, x in zip(buffers, train_xs):
        buffer[:-1] = to_tensor(x, model_device)
    similarities = [cosine_similarity(q, t) for q, t in zip(query_xs, train_xs)]
    probabilities = []
    for row in range(n_query):
        graphs = []
        for v in range(len(MODALITIES)):
            buffers[v][-1] = to_tensor(query_xs[v][row], model_device)
            graphs.append(to_tensor(query_graph(raw_graphs[v], similarities[v][row], k), model_device))
        logits, _ = model(buffers, graphs)
        probabilities.append(F.softmax(logits[-1], dim=0).cpu().numpy())
    return np.stack(probabilities)

def classification_metrics(labels, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(labels), 2) or not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be a finite array of shape (n_samples, 2)")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probabilities must sum to 1 for each sample")
    predictions = probabilities.argmax(axis=1)
    auc = float(roc_auc_score(labels, probabilities[:, 1])) if len(np.unique(labels)) == 2 else None
    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Macro_F1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "AUROC": auc,
    }
