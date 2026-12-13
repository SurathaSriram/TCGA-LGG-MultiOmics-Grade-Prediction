import torch
from torch import nn
import torch.nn.functional as F
from .settings import MODALITIES

class GraphConv(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_normal_(self.weight)

    def forward(self, x, adjacency, alpha=None):
        own = x @ self.weight
        aggregated = adjacency @ own
        if alpha is not None:
            aggregated = torch.lerp(own, aggregated, alpha)
        return aggregated + self.bias

class OmicsGCN(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout):
        super().__init__()
        dims = [input_dim, *hidden_dims]
        self.layers = nn.ModuleList(GraphConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout
        self.classifier = nn.Linear(dims[-1], 2)

    def forward(self, x, adjacency, alpha=None):
        for i, layer in enumerate(self.layers):
            x = F.leaky_relu(layer(x, adjacency, alpha), negative_slope=0.25)
            if i < len(self.layers) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)

class VCDN(nn.Module):
    def __init__(self, num_views, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 ** num_views, hidden_dim),
                                 nn.LeakyReLU(0.25), nn.Linear(hidden_dim, 2))

    def forward(self, branch_logits):
        features = torch.sigmoid(branch_logits[0])
        for logits in branch_logits[1:]:
            features = (features.unsqueeze(2) * torch.sigmoid(logits).unsqueeze(1)).flatten(1)
        return self.net(features)

class MOGONET(nn.Module):
    def __init__(self, input_dims, config):
        super().__init__()
        if len(input_dims) != len(MODALITIES):
            raise ValueError("expect three omics modalities")
        self.branches = nn.ModuleList(
            OmicsGCN(d, config["hidden_dims"], config["dropout"]) for d in input_dims
        )
        self.vcdn = VCDN(len(input_dims), config["vcdn_hidden"])
        self.graph_mix_mode = config.get("graph_mix_mode", "baseline")
        if self.graph_mix_mode not in {"baseline", "shared", "per_omics"}:
            raise ValueError(f"Unknown graph_mix_mode: {self.graph_mix_mode!r}")
        # Keep the baseline parameter layout compatible with old checkpoints.
        if self.graph_mix_mode == "baseline":
            self.register_parameter("graph_mix_logits", None)
        else:
            n_weights = 1 if self.graph_mix_mode == "shared" else len(input_dims)
            self.graph_mix_logits = nn.Parameter(torch.zeros(n_weights))

    def _graph_alphas(self):
        if self.graph_mix_logits is None:
            return (None,) * len(self.branches)
        return self.graph_mix_logits.sigmoid().expand(len(self.branches)).unbind()

    def graph_mix_weights(self):
        return {
            name: 1.0 if alpha is None else float(alpha.detach().cpu())
            for name, alpha in zip(MODALITIES, self._graph_alphas())
        }

    def forward(self, xs, adjacencies):
        # Each branch reuses its alpha in every GCN layer.
        logits = [
            branch(x, adj, alpha)
            for branch, x, adj, alpha in zip(self.branches, xs, adjacencies, self._graph_alphas())
        ]
        return self.vcdn(logits), logits
