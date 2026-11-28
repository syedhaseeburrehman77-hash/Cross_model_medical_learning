"""Loss terms and server-side helpers for MOON + Prototype (moonproto).

    loss = CE(logits, y) + mu * L_MOON(z, z_glob, z_prev) + lam * lam_scale * L_proto(z, y, P)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


class MoonProtoLoss:
    """Holds the hyper-parameters and computes the MOON and prototype terms."""

    def __init__(
        self,
        mu: float = 1.0,
        lam: float = 1.0,
        tau: float = 0.5,
        proto_tau: Optional[float] = None,
        proto_mode: str = "contrastive",
    ):
        if tau <= 0:
            raise ValueError("MOON temperature tau must be > 0.")
        if proto_mode not in ("contrastive", "mse"):
            raise ValueError(f"proto_mode must be 'contrastive' or 'mse', got '{proto_mode}'.")
        self.mu = float(mu)
        self.lam = float(lam)
        self.tau = float(tau)
        self.proto_tau = float(proto_tau) if proto_tau else self.tau
        if self.proto_tau <= 0:
            raise ValueError("proto_tau must be > 0.")
        self.proto_mode = proto_mode

    def moon_loss(self, z: torch.Tensor, z_glob: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        """Model-contrastive loss: positive = global model features, negative = previous local."""
        pos = F.cosine_similarity(z, z_glob, dim=-1)
        neg = F.cosine_similarity(z, z_prev, dim=-1)
        logits = torch.stack((pos, neg), dim=1) / self.tau
        targets = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        return F.cross_entropy(logits, targets)

    def proto_loss(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        protos: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pull z toward its class's global prototype.

        Only samples whose class prototype exists (mask[y] == True) contribute.
        contrastive: CE over cosine similarities to all available prototypes.
        mse:         MSE between z and its class prototype.
        """
        if protos.size(1) != z.size(1):
            raise ValueError(
                f"Prototype dim {protos.size(1)} != feature dim {z.size(1)}; "
                "global prototypes come from a different feature layer/model."
            )
        labels = labels.long()
        mask = mask.bool()
        valid = mask[labels]
        if not valid.any():
            return z.new_zeros(())

        z_v, y_v = z[valid], labels[valid]
        protos = protos.to(dtype=z.dtype)

        if self.proto_mode == "mse":
            return F.mse_loss(z_v, protos[y_v])

        sims = F.normalize(z_v, dim=1, eps=1e-8) @ F.normalize(protos, dim=1, eps=1e-8).t()
        sims = sims / self.proto_tau
        sims = sims.masked_fill(~mask.unsqueeze(0), float("-inf"))
        return F.cross_entropy(sims, y_v)


def aggregate_protos(
    list_of_sums: List[torch.Tensor],
    list_of_counts: List[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Sample-weighted global prototypes from per-client feature sums and counts.

    Returns (protos [C, d], mask [C]); mask is True where at least one sample was seen.
    """
    if not list_of_sums:
        return None, None
    sums = torch.stack([s.float() for s in list_of_sums]).sum(0)
    counts = torch.stack([c.float() for c in list_of_counts]).sum(0)
    mask = counts > 0
    protos = sums / counts.clamp(min=1.0).unsqueeze(1)
    return protos, mask


def warmup_scale(server_round: int, warmup_rounds: int = 1, ramp_rounds: int = 1) -> float:
    """0 for rounds <= warmup_rounds, then linear ramp to 1 over ramp_rounds, then 1."""
    if server_round <= warmup_rounds:
        return 0.0
    if ramp_rounds <= 0:
        return 1.0
    return float(min(1.0, (server_round - warmup_rounds) / float(ramp_rounds)))
