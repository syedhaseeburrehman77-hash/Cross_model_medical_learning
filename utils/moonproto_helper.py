"""File exchange helpers for MOON + Prototype (moonproto).

Clients write their per-class feature sums/counts; the server writes aggregated global
prototypes that clients load in the next round. Same file-based convention as fedcm_moon.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch

MOONPROTO_DIR = Path("results/moonproto")


def client_proto_path(partition_id: int, server_round: int) -> Path:
    return MOONPROTO_DIR / f"client_{partition_id}_round_{server_round}.pt"


def global_proto_path(server_round: int) -> Path:
    """Global prototypes to be USED in `server_round`."""
    return MOONPROTO_DIR / f"global_protos_round_{server_round}.pt"


def save_client_protos(partition_id: int, server_round: int, sums: torch.Tensor,
                       counts: torch.Tensor) -> None:
    MOONPROTO_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"sums": sums, "counts": counts, "partition_id": partition_id,
                "round": server_round}, client_proto_path(partition_id, server_round))


def load_global_protos(server_round: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    path = global_proto_path(server_round)
    if not path.exists():
        return None, None
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["protos"], data["mask"]
