"""BDH-GPU exactly as in the paper's Definition 4 / Eq. (8) (arXiv:2509.26507), for comparison with bdh.py.

Paper (Def. 4), per layer l, token t:
    x_{t,l}  = x_{t,l-1} + (D_x v*_{t,l-1})^+            # residual in neuron space n, ReLU on the increment only
    a*_{t,l} = sum_{tau<t} v*_{tau,l-1} x_{tau,l}^T U^{t-tau} x_{t,l}
    y_{t,l}  = (D_y LN(a*_{t,l}))^+ * x_{t,l}
    v*_{t,l} = LN(E y_{t,l})                               # no residual in d space
with x_{t,0} = 0, v*_{t,0} = LN(embedding), logits from v*_{t,L}.

bdh.py instead keeps the residual in d space: v_l = LN(v_{l-1} + LN(y E)), x_l = (D_x v_l)^+ recomputed
each layer. Parameters (shapes, init) are identical, so the two differ only in where the residual / LN sit.
"""
import torch
import torch.nn.functional as F

import bdh


class BDHEq8(bdh.BDH):
    def forward(self, idx, targets=None, return_stats=False):
        C = self.config
        B, T = idx.size()
        D, nh = C.n_embd, C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        v = self.ln(self.embed(idx)).unsqueeze(1)  # v*_{t,0}: B, 1, T, D
        x = None
        stats = []
        for _ in range(C.n_layer):
            inc = F.relu(v @ self.encoder)  # (D_x v*)^+ : B, nh, T, N
            x = inc if x is None else x + inc  # accumulate beliefs across layers
            a = self.ln(self.attn(Q=x, K=x, V=v))  # keys = queries = x_{.,l}, values = v*_{.,l-1}
            y = F.relu(a @ self.encoder_v) * x
            if return_stats:
                stats.append(((x > 0).float().mean().item(), (y > 0).float().mean().item(),
                              x.float().norm(dim=-1).mean().item()))
            y = self.drop(y)
            v = self.ln(y.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder)  # v*_{t,l} = LN(E y)

        logits = v.view(B, T, D) @ self.lm_head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        if return_stats:
            return logits, loss, stats
        return logits, loss
