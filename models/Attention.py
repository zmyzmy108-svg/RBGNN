import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttentionGate(nn.Module):
    """
    Multi-Head Attention Gate (MHAG) with per-graph masking.

    Inputs:
      x: (N, dx) original features
      h: (N, D) structural features (D == feature_dim)
      batch: (N,) graph ids in [0, G-1]

    Output:
      refined_x: (N, D)
    """

    def __init__(self, feature_dim: int, num_heads: int = 4, beta: float = 1.0, theta: float = 0.5):
        super().__init__()
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.beta = beta
        self.theta = theta
        self.head_dim = feature_dim // num_heads

        # QKV projections (on h)
        self.W_Q = nn.Linear(feature_dim, feature_dim)
        self.W_K = nn.Linear(feature_dim, feature_dim)
        self.W_V = nn.Linear(feature_dim, feature_dim)
        self.W_o = nn.Linear(feature_dim, feature_dim)

        # lazy projector if x dim != feature_dim
        self.x_to_h = None  # type: ignore[assignment]

    def _masked_attention(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Compute attention with per-graph block-diagonal mask.

        Q, K, V: (H, N, hd)
        batch: (N,)
        returns context: (H, N, hd)
        """
        H, N, hd = Q.shape
        device = Q.device

        # scores: (H, N, N)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(hd)

        # build mask: allow attention only within same graph
        # mask_same: (N, N) bool
        mask_same = (batch.unsqueeze(0) == batch.unsqueeze(1))
        mask = (~mask_same).to(device)  # True where we want to mask
        # apply mask: set to -inf before softmax
        scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))

        alpha = torch.softmax(scores, dim=-1)
        context = torch.matmul(alpha, V)
        return context

    def forward(self, x: torch.Tensor, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        device = h.device
        N, D = h.shape
        H = self.num_heads
        hd = self.head_dim

        # project x to feature_dim if needed
        if x.size(1) != self.feature_dim:
            if self.x_to_h is None:
                self.x_to_h = nn.Linear(x.size(1), self.feature_dim).to(device)
            x_proj = self.x_to_h(x)
        else:
            x_proj = x

        # multi-head attention from h
        Q = self.W_Q(h).view(N, H, hd).permute(1, 0, 2)  # (H,N,hd)
        K = self.W_K(h).view(N, H, hd).permute(1, 0, 2)
        V = self.W_V(h).view(N, H, hd).permute(1, 0, 2)

        context = self._masked_attention(Q, K, V, batch)  # (H,N,hd)
        context = context.permute(1, 0, 2).contiguous().view(N, H * hd)
        m_i = self.W_o(context)  # (N, D)

        # per-node scalar gate then broadcast
        m_scalar = m_i.mean(dim=1, keepdim=True)
        kappa_i = torch.sigmoid(m_scalar - self.theta)
        refined_x = (1.0 - kappa_i) * x_proj + kappa_i * h

        return refined_x.to(device)
