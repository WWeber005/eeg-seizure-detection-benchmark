import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConstructor(nn.Module):
    
    def __init__(self, num_nodes, embedding_dim, top_k=8, hidden_dim=128):
        super().__init__()
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.top_k = top_k

       
        self.graph_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_nodes)
        )

    def forward(self, Z_t):
        """
        Z_t: [B, T, N, d] - Node embeddings
        Y_t: Optional labels
        Z_prev: Optional previous node embeddings

        Returns:
            Z_hat: [B, T, N, d]
            A_norm: [B, T, N, N]
            A_sparse: [B, T, N, N]
            phi: [B, T, N, N]
            losses: dict
        """

        # Dynamic adjacency matrix
        A_t = self.graph_mlp(Z_t).abs()

        # Min-Max normalization
        A_min = A_t.min(dim=-1, keepdim=True)[0]
        A_max = A_t.max(dim=-1, keepdim=True)[0]

        A_norm = (A_t - A_min) / (A_max - A_min + 1e-8)

        # Remove self-connections
        mask = torch.eye(
            self.num_nodes,
            device=Z_t.device,
            dtype=torch.bool
        )

        A_norm = A_norm.masked_fill(mask, 0.0)

        # Top-K sparsification
        A_sparse = torch.zeros_like(A_norm)

        topk = torch.topk(A_norm, self.top_k, dim=-1)
        indices = topk.indices

        A_sparse.scatter_(-1, indices, topk.values)

        # Eq (1): Self-expressiveness
        Z_hat = torch.matmul(A_sparse, Z_t)
        L_reconstruct = F.mse_loss(Z_hat, Z_t)

        # Eq (2): Information Bottleneck
        # Computed separately in loss.py
        L_IB_predict = torch.tensor(0.0, device=Z_t.device)
        L_IB_redundancy = torch.tensor(0.0, device=Z_t.device)

        # Temporal smoothness
        L_smooth = torch.tensor(0.0, device=Z_t.device)

        if Z_t.size(1) > 1:
            L_smooth = F.mse_loss(
                A_norm[:, 1:],
                A_norm[:, :-1]
            )

        # Edge confidence
        phi = A_sparse.abs()

        return Z_hat, A_norm, A_sparse, phi, {
            "reconstruct": L_reconstruct,
            "smooth": L_smooth,
            "IB_predict": L_IB_predict,
            "IB_redundancy": L_IB_redundancy
        }