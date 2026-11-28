"""MOON + Prototype server strategy (algorithm = "moonproto").

FedAvg for model weights, plus:
  * broadcasts "server-round" and "moonproto-lam-scale" (warm-up / ramp) to clients;
  * aggregates the per-client prototype sums/counts written by the clients into global
    prototypes and saves them for the next round.

Prototypes travel through files in results/moonproto (same convention as fedcm_moon),
because Flower replies must carry exactly one ArrayRecord.
"""

from typing import Iterable

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message
from flwr.serverapp.strategy import FedAvg

from utils.moonproto_helper import MOONPROTO_DIR, client_proto_path, global_proto_path
from .moon_proto_loss import aggregate_protos, warmup_scale

class MoonProto(FedAvg):

    def __init__(self, warmup_rounds: int = 1, ramp_rounds: int = 1, num_rounds: int = 10,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.warmup_rounds = int(warmup_rounds)
        self.ramp_rounds = int(ramp_rounds)
        self.num_rounds = int(num_rounds)

        # Remove prototypes left over from a previous run
        MOONPROTO_DIR.mkdir(parents=True, exist_ok=True)
        for f in MOONPROTO_DIR.glob("*.pt"):
            f.unlink()

        print(f"[MoonProto Strategy] rounds={self.num_rounds}, "
              f"warmup={self.warmup_rounds}, ramp={self.ramp_rounds}")

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid) -> Iterable[Message]:
        config["server-round"] = server_round
        config["moonproto-lam-scale"] = warmup_scale(server_round, self.warmup_rounds,
                                                     self.ramp_rounds)
        print(f"\n[MoonProto Round {server_round}] lam_scale={config['moonproto-lam-scale']:.3f}, "
              f"global protos available={global_proto_path(server_round).exists()}")
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        replies = list(replies)
        result = super().aggregate_train(server_round, replies)

        sums, counts = [], []
        for msg in replies:
            if msg.has_error():
                continue
            pid = int(msg.content["metrics"]["partition-id"])
            path = client_proto_path(pid, server_round)
            if not path.exists():
                print(f"[MoonProto Warning] No prototypes from client {pid} in round {server_round}")
                continue
            data = torch.load(path, map_location="cpu", weights_only=False)
            sums.append(data["sums"])
            counts.append(data["counts"])

        protos, mask = aggregate_protos(sums, counts)
        if protos is not None:
            torch.save({"protos": protos, "mask": mask, "round": server_round},
                       global_proto_path(server_round + 1))
            total = torch.stack(counts).sum(0)
            print(f"[MoonProto Round {server_round}] aggregated prototypes from {len(sums)} clients: "
                  + ", ".join(f"C{c}={int(n)}" for c, n in enumerate(total.tolist())))
        return result
