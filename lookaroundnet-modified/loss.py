import torch
import torch.nn as nn
import torch.nn.functional as F

class BilinearScorer(nn.Module):
    """
    Bilinear scorer for InfoNCE term (I(A;Y)).
    """
    def __init__(self, a_dim, y_dim):
        super().__init__()
        self.scorer = nn.Bilinear(a_dim, y_dim, 1)

    def forward(self, A_feat, Y_feat):
        # A_feat: [B, d], Y_feat: [B, d2]
        return self.scorer(A_feat, Y_feat)

class DonskerCritic(nn.Module):
    def __init__(self, a_dim, z_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(a_dim + z_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, A_flat, Z):
        # A_flat: [B, d1], Z: [B, d2]
        in_vec = torch.cat([A_flat, Z], dim=-1)
        return self.net(in_vec)

class IRENE_Loss(nn.Module):
    """
    Total loss for IRENE model:
        - IB-Graph loss (self-expression + redundancy + info)
        - Temporal smoothness
        - Reconstruction
    """
    def __init__(self, lambda1=1.0, lambda2=1.0, lambda3=1.0, 
                 a_dim=None, z_dim=None, y_dim=2): # y_dim = 2 and not 1 because use one hot encoding  when computing BilinearScorer 
        super().__init__()
        self.lambda1 = lambda1  # redundancy penalty
        self.lambda2 = lambda2  # info maximization
        self.lambda3 = lambda3  # smoothness
        assert a_dim is not None and z_dim is not None
        self.critic = DonskerCritic(a_dim, z_dim)
        self.scorer = BilinearScorer(a_dim, y_dim)

    def forward(self, Z, A, Y, losses, *, return_stats=True):
        """
        Z: [B, T, N, d] (node embeddings)
        A: [B, T, N, N] (adjacency matrices)
        Y: [B] (classification labels)
        losses: dict from GraphConstructor
        """
        B, T, N, d = Z.shape

        # === 1. Self-expression loss ===
        L_rec = losses["reconstruct"]

        # === 2. Redundancy loss: Donsker-Varadhan ===
    
        A_flat = A.reshape(B * T, N * N)
        Z_flat = Z.mean(dim=2).reshape(B * T, d)

        # Positive samples
        T_pos = self.critic(A_flat, Z_flat).mean()

        # Negative samples
        idx_perm = torch.randperm(B * T, device=Z.device)

        T_neg = torch.exp(
            self.critic(A_flat[idx_perm], Z_flat)
        ).mean()

        L_redundancy = T_pos - torch.log(T_neg + 1e-8)

        # === 3. Info term: InfoNCE lower bound on I(A;Y) ===

        # manage dimension to keep consistence with original code
        A_central = A[:, 85:128]
        A_mean = A_central.mean(dim=1)
        A_flat_info = A_mean.reshape(B, N * N)

        Y = F.one_hot(Y, num_classes=2).float()

        pos_score = self.scorer(A_flat_info, Y).squeeze(-1)

        Y_neg = Y[torch.randperm(B, device=Z.device)]

        neg_score = self.scorer(A_flat_info, Y_neg).squeeze(-1)

        logits = torch.stack([pos_score, neg_score], dim=1)

        labels = torch.zeros(B, dtype=torch.long, device=Z.device)
        L_info = F.cross_entropy(logits, labels)

        # === 4. Temporal smoothness: L2 between A and A_prev ===
        L_smooth = losses["smooth"]

        # === 5. Total IB-Graph loss and final loss ===
        L_ib = L_rec + self.lambda1 * L_redundancy + self.lambda2 * L_info

        L_total = L_ib + self.lambda3 * L_smooth

        if not return_stats:
            return L_total, None
        return L_total, {
            "ib": L_ib.item(),
            "rec": L_rec.item(),
            "redundancy": L_redundancy.item(),
            "info": L_info.item(),
            "smooth": L_smooth.item(),
            "total": L_total.item()
        }
