import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from .settings import DEVICE

def normalize_adjacency(raw):
    degree = raw.sum(axis=1)
    if not np.isfinite(raw).all() or (raw < 0).any() or (degree <= 0).any():
        raise ValueError("adjacency matrix must be non-negative and each node must have a positive degree")
    inv = 1.0 / np.sqrt(degree)
    return np.asarray(raw * inv[:, None] * inv[None, :], dtype=np.float32)

def training_graph(x, k):
    n = len(x)
    if n < 2 or k < 1:
        raise ValueError("to build a graph, at least 2 training samples are required, and k >= 1")
    weights = np.clip(cosine_similarity(x), 0.0, 1.0).astype(np.float32)
    scores = weights.copy()
    np.fill_diagonal(scores, -np.inf)
    neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :min(k, n - 1)]
    raw = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    raw[rows, neighbors] = weights[rows, neighbors]
    raw = np.maximum(raw, raw.T)
    np.fill_diagonal(raw, 1.0)
    return raw

def query_graph(raw_train, similarities, k):
    n = len(raw_train)
    raw = np.zeros((n + 1, n + 1), dtype=np.float32)
    raw[:n, :n] = raw_train
    weights = np.clip(similarities, 0.0, 1.0)
    neighbors = np.argsort(-weights, kind="stable")[:min(k, n)]
    raw[n, neighbors] = weights[neighbors]
    raw[neighbors, n] = weights[neighbors]
    raw[n, n] = 1.0
    return normalize_adjacency(raw)

def to_tensor(x, device=DEVICE):
    return torch.as_tensor(x, dtype=torch.float32, device=device)
