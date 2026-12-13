import random
import numpy as np
import torch

CONFIG = {
    "seed": 42,
    "k_neighbors": 10,
    "graph_mix_mode": "baseline",
    "max_features": {"rna": 2000, "mirna": None, "meth": 2000},
    "hidden_dims": [128, 64, 32],
    "vcdn_hidden": 32,
    "dropout": 0.5,
    "pretrain_epochs": 30,
    "epochs": 120,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "branch_loss_weight": 0.5,
    "class_weighted_loss": True,
    "log_every": 30,
    "cpu_threads": 4,
}
FEATURE_COUNTS = (100, 200, 500, 1000, 2000)
# Sweep overrides max_features for ALL modalities, including miRNA.
MODALITIES = ("rna", "mirna", "meth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
