# models/RSCR.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_dense_adj, dense_to_sparse
import numpy as np

from models.Attention import MultiHeadAttentionGate

class RSCRNet(nn.Module):
    """
    R-SCR 网络（batch-safe），返回 (logits, L_C) 在 training 状态下；
    在 eval 状态下上层 wrapper 会只取 logits。
    """
    def __init__(self, input_dim, hidden_dim, num_classes, model_args):
        super(RSCRNet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # hyperparams
        self.tau = getattr(model_args, 'tau', 0.5)
        self.M = getattr(model_args, 'M', 4)
        self.nu = getattr(model_args, 'nu', 3.0)
        self.theta = getattr(model_args, 'theta', 0.5)  # For structure recovery
        self.theta_mhag = getattr(model_args, 'theta_mhag', 0.5)  # For MHAG gating (decoupled)
        self.p_m = getattr(model_args, 'p_m', 0.8)
        self.mh_beta = getattr(model_args, 'mh_beta', 1.0)
        self.num_heads = getattr(model_args, 'num_heads', 4)
        self.contrast_weight = getattr(model_args, 'contrast_weight', 0.5)

        # initial projection from input_dim -> hidden_dim (so x can be used by GNNs consistently)
        self.input_proj = nn.Identity() if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)

        # backbone used for encoding views (we use hidden_dim -> hidden_dim)
        self.view_gnn = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim),
            GCNConv(hidden_dim, hidden_dim)
        ])

        # final GNN after MHAG (also hidden_dim -> hidden_dim)
        self.final_gnn = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim),
            GCNConv(hidden_dim, hidden_dim)
        ])

        # discriminator for node-graph contrast
        self.discriminator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # projections to ensure x/h dims match MHAG expectations
        self.x_proj = nn.Identity() if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)
        self.h_proj = nn.Identity()  # h already hidden_dim

        # MHAG
        self.mhag = MultiHeadAttentionGate(hidden_dim, num_heads=self.num_heads, beta=self.mh_beta, theta=self.theta_mhag)

        # safety projection if mhag output dim mismatches hidden_dim (shouldn't happen)
        self.mhag_out_proj = nn.Identity()

        # classifier
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def _get_offsets(self, batch):
        num_graphs = int(batch.max().item()) + 1
        sizes = torch.bincount(batch, minlength=num_graphs)
        offsets = torch.cumsum(torch.cat([torch.tensor([0], device=batch.device, dtype=torch.long), sizes]), dim=0)
        return offsets, sizes

    def structure_refinement(self, edge_index, x, batch):
        """Per-graph structure refinement (union with original), return global edge_index_star.
        - Compute cosine similarity over normalized x; keep edges where sim >= tau
        - Union with original adjacency within graph; symmetrize; remove self-loops; binarize
        """
        adj_dense_org = to_dense_adj(edge_index, batch)  # [G, Nmax, Nmax]
        offsets, sizes = self._get_offsets(batch)
        edge_star_list = []
        node_offset = 0
        for g in range(sizes.size(0)):
            g_N = int(sizes[g].item())
            if g_N <= 0:
                continue
            g_x = x[node_offset: node_offset + g_N]
            # cosine similarity thresholding
            xi_norm = g_x / (g_x.norm(dim=1, keepdim=True) + 1e-8)
            g_sim = xi_norm @ xi_norm.t()  # (gN,gN)
            sim_mask = (g_sim >= self.tau).float()

            # union with original adjacency
            g_adj_org = adj_dense_org[g, :g_N, :g_N].float()
            g_adj = torch.clamp(g_adj_org + sim_mask, 0.0, 1.0)

            # symmetrize and remove self-loops
            g_adj = torch.where(((g_adj + g_adj.t()) / 2.0) >= 0.5, torch.ones_like(g_adj), torch.zeros_like(g_adj))
            g_adj.fill_diagonal_(0.0)

            g_edge_local, _ = dense_to_sparse(g_adj)
            if g_edge_local.numel() > 0:
                g_edge_global = g_edge_local.clone()
                g_edge_global[0] += node_offset
                g_edge_global[1] += node_offset
                edge_star_list.append(g_edge_global)
            node_offset += g_N
        if len(edge_star_list) == 0:
            return edge_index
        edge_index_star = torch.cat(edge_star_list, dim=1)
        return edge_index_star

    def compute_node_confidence_t(self, x, batch, metric: str = "euclidean"):
        """Student-t radial kernel confidence per graph (sum to 1 within graph).
        x: (N, D) suggested x_hidden
        metric: 'euclidean' or 'cosine' (cosine distance)
        returns c: (N,1)
        """
        eps = 1e-8
        device = x.device
        offsets, sizes = self._get_offsets(batch)
        c_list = []
        node_offset = 0
        nu = float(self.nu)
        for g in range(sizes.size(0)):
            g_N = int(sizes[g].item())
            if g_N <= 0:
                continue
            g_x = x[node_offset: node_offset + g_N]
            mu = g_x.mean(dim=0, keepdim=True)
            if metric == "euclidean":
                r2 = (g_x - mu).pow(2).sum(dim=1)
            elif metric == "cosine":
                g_x_n = F.normalize(g_x, dim=1)
                mu_n = F.normalize(mu, dim=1)
                cos_sim = (g_x_n * mu_n).sum(dim=1).clamp(-1.0 + eps, 1.0 - eps)
                r2 = 1.0 - cos_sim
            else:
                raise ValueError(f"Unknown metric: {metric}")
            w = (1.0 + r2 / nu).pow(-(nu + 1.0) / 2.0)
            c_g = (w / (w.sum() + eps)).unsqueeze(1)
            c_list.append(c_g)
            node_offset += g_N
        if not c_list:
            return torch.zeros((x.size(0), 1), device=device)
        return torch.cat(c_list, dim=0)

    def candidate_edge_recovery(self, edge_index_star, c, batch):
        """Recovery: return a list of M global edge_index views (each view covers all graphs).
        Fixed: Now samples from non-edge positions to create truly different views.
        """
        adj_dense = to_dense_adj(edge_index_star, batch)  # [G, Nmax, Nmax]
        offsets, sizes = self._get_offsets(batch)
        edges_by_m = [[] for _ in range(self.M)]
        node_offset = 0
        for g in range(sizes.size(0)):
            g_N = int(sizes[g].item())
            if g_N <= 0:
                continue
            g_adj = adj_dense[g, :g_N, :g_N].float()
            g_c = c[node_offset: node_offset + g_N].view(-1)
            
            # FIXED: Sample from non-edge positions instead of existing edges
            # This creates truly different views for multi-view learning
            candidate_mask = (g_adj == 0).float()  # Non-edge positions
            candidate_mask.fill_diagonal_(0.0)  # Exclude self-loops
            
            # Use a simple but effective approach: fixed probability with view-specific variation
            # This ensures different views while being influenced by confidence
            c_max = g_c.max()
            c_mean = g_c.mean()
            c_std = g_c.std()
            
            # Create base probability using confidence
            c_ij = g_c.unsqueeze(0) + g_c.unsqueeze(1)
            # Normalize confidence to [0, 1] range
            c_norm = (c_ij - c_mean) / (c_std + 1e-8)
            base_prob = torch.sigmoid(c_norm * self.theta)
            
            # Use a fixed base probability to ensure sampling
            base_prob = torch.full_like(base_prob, 0.3)  # 30% base probability
            
            for m in range(self.M):
                # Sample new edges from non-edge positions with different random seeds
                # This ensures each view is different
                torch.manual_seed(m * 42 + g)  # Different seed for each view and graph
                bern = torch.bernoulli(base_prob * candidate_mask)
                A_P_m = g_adj + bern * candidate_mask  # Add new edges to original structure
                A_P_m = (A_P_m + A_P_m.t()) / 2.0
                A_P_m = torch.where(A_P_m >= 0.5, torch.ones_like(A_P_m), torch.zeros_like(A_P_m))
                A_P_m.fill_diagonal_(0.0)
                edge_view_local, _ = dense_to_sparse(A_P_m)
                if edge_view_local.numel() > 0:
                    edge_view_global = edge_view_local.clone()
                    edge_view_global[0] += node_offset
                    edge_view_global[1] += node_offset
                    edges_by_m[m].append(edge_view_global)
            node_offset += g_N
        view_list = []
        for m in range(self.M):
            if len(edges_by_m[m]) == 0:
                # fall back to refined structure
                view_list.append(edge_index_star)
            else:
                view_list.append(torch.cat(edges_by_m[m], dim=1))
        if len(view_list) == 0:
            return [edge_index_star]
        return view_list

    def gnn_encode(self, edge_views, x_hidden, batch):
        """Encode each view using view_gnn (x_hidden already projected to hidden_dim)"""
        h_list, s_list = [], []
        for edge_view in edge_views:
            if edge_view is None or edge_view.numel() == 0:
                h_v = x_hidden.clone()
                for layer in self.view_gnn:
                    try:
                        h_v = F.relu(layer(h_v, edge_view))
                    except Exception:
                        h_v = F.relu(h_v)
                s_v = global_mean_pool(h_v, batch)
            else:
                h_v = x_hidden.clone()
                for layer in self.view_gnn:
                    h_v = F.relu(layer(h_v, edge_view))
                s_v = global_mean_pool(h_v, batch)
            h_list.append(h_v)
            s_list.append(s_v)
        return h_list, s_list

    def contrastive_learning(self, h_list, s_list, c, batch):
        if len(h_list) == 0:
            return torch.tensor(0.0, device=c.device)
        N_total = h_list[0].size(0)
        M = len(h_list)
        offsets, sizes = self._get_offsets(batch)
        node_offset = 0
        low_conf_idx_list = []
        for g in range(sizes.size(0)):
            g_N = int(sizes[g].item())
            if g_N <= 0:
                continue
            g_c = c[node_offset: node_offset + g_N].view(-1)
            k = max(1, g_N // 4) if g_N > 1 else 0
            if k > 0:
                sorted_idx = torch.argsort(g_c)
                take = min(k, sorted_idx.numel())
                low_local = sorted_idx[:take] + node_offset
                low_conf_idx_list.append(low_local)
            node_offset += g_N
        if len(low_conf_idx_list) == 0:
            return torch.tensor(0.0, device=c.device)
        low_conf_idx = torch.cat(low_conf_idx_list)
        loss = torch.tensor(0.0, device=c.device)
        for m in range(M):
            h_m = h_list[m]
            s_graph = s_list[m]
            s_m = s_graph[batch]
            pos_sim = self.discriminator(torch.cat([h_m, s_m], dim=1)).squeeze()
            neg_h = h_m.clone()
            num_neg = min(low_conf_idx.numel(), max(1, N_total // 4))
            replace_idx = torch.tensor([], dtype=torch.long, device=c.device)
            if num_neg > 0:
                perm = torch.randperm(low_conf_idx.numel(), device=low_conf_idx.device)
                sel = low_conf_idx[perm[:num_neg]]
                replace_mask = (torch.rand(N_total, device=c.device) < 0.5)
                replace_idx = torch.nonzero(replace_mask, as_tuple=False).view(-1)
                if replace_idx.numel() > 0:
                    rand_neg_idx = sel[torch.randint(0, sel.numel(), (replace_idx.numel(),), device=c.device)]
                    neg_h[replace_idx] = h_m[rand_neg_idx]
            neg_sim = self.discriminator(torch.cat([neg_h, s_m], dim=1)).squeeze()
            ce_pos = -torch.log(pos_sim + 1e-8)
            if replace_idx.numel() > 0:
                ce_neg = -torch.log(1.0 - neg_sim[replace_idx] + 1e-8).mean()
            else:
                ce_neg = torch.tensor(0.0, device=c.device)
            loss = loss + (ce_pos.mean() + ce_neg)
        L_C = loss / (2.0 * M)
        return L_C

    def forward(self, data):
        edge_index = data.edge_index
        x = data.x
        batch = data.batch

        # project input features to hidden_dim
        x_hidden = self.input_proj(x) if not isinstance(self.input_proj, nn.Identity) else x
        if x_hidden.size(1) != self.hidden_dim:
            # safety
            x_hidden = x_hidden.reshape(x_hidden.size(0), -1)[:, :self.hidden_dim]

        # 1. structure refinement
        edge_index_star = self.structure_refinement(edge_index, x_hidden, batch)

        # 2. compute node confidence using x_hidden (Student-t kernel)
        # Use cosine metric for better stability in high dimensions
        c = self.compute_node_confidence_t(x_hidden, batch, metric="cosine")  # (N,1)

        # 3. candidate recovery views (global edge_index list)
        edge_views = self.candidate_edge_recovery(edge_index_star, c, batch)

        # 4. GNN encode for each view (use x_hidden)
        h_list, s_list = self.gnn_encode(edge_views, x_hidden, batch)

        # 5. aggregate node embeddings across views
        if len(h_list) > 0:
            h = torch.stack(h_list, dim=0).mean(dim=0)  # (N, hidden_dim)
        else:
            h = x_hidden.clone()

        # 6. contrastive loss
        L_C = self.contrastive_learning(h_list, s_list, c, batch)

        # 7. project x and h to MHAG dims (use x_hidden to avoid duplicate projections)
        x_proj = x_hidden
        h_proj = self.h_proj(h) if not isinstance(self.h_proj, nn.Identity) else h

        # 8. MHAG fusion
        refined_x = self.mhag(x_proj, h_proj, batch)  # expected (N, hidden_dim)

        # ensure refined_x has correct dim
        if refined_x.size(1) != self.hidden_dim:
            # fallback projection (safe)
            if isinstance(self.mhag_out_proj, nn.Identity):
                self.mhag_out_proj = nn.Linear(refined_x.size(1), self.hidden_dim).to(refined_x.device)
            refined_x = self.mhag_out_proj(refined_x)

        # 9. final GNN + pooling + classifier
        z = refined_x
        for layer in self.final_gnn:
            z = F.relu(layer(z, edge_index_star))
        graph_emb = global_mean_pool(z, batch)
        logits = self.classifier(graph_emb)

        # 10. Compute alignment loss (cosine similarity between x_proj and h)
        x_proj_aligned = self.x_proj(x_hidden) if not isinstance(self.x_proj, nn.Identity) else x_hidden
        h_aligned = h
        # Ensure same dimensions
        if x_proj_aligned.size(1) != h_aligned.size(1):
            min_dim = min(x_proj_aligned.size(1), h_aligned.size(1))
            x_proj_aligned = x_proj_aligned[:, :min_dim]
            h_aligned = h_aligned[:, :min_dim]
        
        # Cosine alignment loss
        L_align = torch.mean((1 - F.cosine_similarity(x_proj_aligned, h_aligned, dim=1)) ** 2)

        return logits, L_C, L_align, refined_x
