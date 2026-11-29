"""Fed-CAMP (Federated Calibrated-Margin Adaptive Modality Prototypes) Server Strategy.

Responsibilities:
1. Standard FedAvg on 100% of model parameters (produces ONE single global model).
2. Modality Master Prototype Aggregation:
   Aggregates class prototypes separately for each modality and normalizes them onto unit hypersphere.
3. Broadcasts modality master prototypes to clients for cross-modal contrastive alignment.
"""

from collections import OrderedDict
import copy
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import torch
import torch.nn.functional as F
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, RecordDict
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import sample_nodes

FEDCAMP_DIR = Path("results/fedcamp")


class FedCAMP(FedAvg):
    """Server Strategy for Fed-CAMP."""

    def __init__(
        self,
        lambda_param: float = 0.1,
        temperature: float = 0.5,
        warmup_rounds: int = 1,
        num_rounds: int = 10,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lambda_param = float(lambda_param)
        self.temperature = float(temperature)
        self.warmup_rounds = int(warmup_rounds)
        self.num_rounds = int(num_rounds)

        FEDCAMP_DIR.mkdir(parents=True, exist_ok=True)
        for f in FEDCAMP_DIR.glob("*.pt"):
            f.unlink()

        # Modality master prototypes: Dict[modality, Dict[class_id, Tensor]]
        self.master_prototypes: Dict[str, Dict[int, torch.Tensor]] = {}
        self.modality_counts: Dict[str, Dict[int, int]] = {}

        print(
            f"[Fed-CAMP Strategy Initialized] "
            f"Total Rounds={self.num_rounds}, Warmup={self.warmup_rounds}, "
            f"Lambda={self.lambda_param}, Temperature={self.temperature}"
        )

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid
    ) -> Iterable[Message]:
        """Configure client training and broadcast master prototypes."""
        all_node_ids = list(grid.get_node_ids())
        num_nodes = int(len(all_node_ids) * self.fraction_train)
        sample_size = max(num_nodes, self.min_train_nodes)
        node_ids, _ = sample_nodes(grid, self.min_available_nodes, sample_size)

        is_warmup = (server_round <= self.warmup_rounds)
        current_lambda = 0.0 if is_warmup else self.lambda_param

        # Save current master prototypes to disk for clients to read
        if not is_warmup and self.master_prototypes:
            torch.save(
                {
                    "round": server_round,
                    "master_prototypes": self.master_prototypes,
                },
                FEDCAMP_DIR / f"server_round_{server_round}_guidance.pt"
            )

        messages = []
        for node_id in node_ids:
            client_config = copy.deepcopy(config)
            client_config["server-round"] = server_round
            client_config["fedcamp-lambda"] = current_lambda
            client_config["fedcamp-temperature"] = self.temperature
            client_config["is-warmup"] = is_warmup

            messages.append(
                Message(
                    content=RecordDict({
                        "arrays": arrays,
                        "config": client_config,
                    }),
                    message_type=MessageType.TRAIN,
                    dst_node_id=node_id,
                )
            )

        stage_str = "WARM-UP (Standard FedAvg, lambda=0)" if is_warmup else f"PROTOTYPE CONTRAST (lambda={current_lambda})"
        print(f"\n[Fed-CAMP Round {server_round}/{self.num_rounds}] Stage: {stage_str}")
        return messages

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        """Aggregate model weights (100% via FedAvg) and update modality prototypes."""
        replies = list(replies)
        valid_replies = [msg for msg in replies if not msg.has_error()]

        if not valid_replies:
            return None, {}

        # 1. Standard FedAvg on 100% of model weights
        all_states = [msg.content["arrays"].to_torch_state_dict() for msg in valid_replies]
        all_weights = [float(msg.content["metrics"].get("num-samples", 1.0)) for msg in valid_replies]

        total_weight = sum(all_weights)
        norm_weights = [w / total_weight for w in all_weights]

        aggregated_state = OrderedDict()
        for key in all_states[0].keys():
            if torch.is_floating_point(all_states[0][key]):
                acc = torch.zeros_like(all_states[0][key], dtype=torch.float32)
                for state, nw in zip(all_states, norm_weights):
                    acc += nw * state[key].float()
                aggregated_state[key] = acc.to(all_states[0][key].dtype)
            else:
                acc_val = sum(nw * state[key].float().item() for state, nw in zip(all_states, norm_weights))
                aggregated_state[key] = torch.tensor(round(acc_val), dtype=all_states[0][key].dtype)

        # 2. Collect and aggregate client prototypes by modality
        client_proto_files = list(FEDCAMP_DIR.glob(f"client_*_round_{server_round}.pt"))
        if client_proto_files:
            modality_sums: Dict[str, Dict[int, torch.Tensor]] = {}
            modality_counts: Dict[str, Dict[int, int]] = {}

            for p_file in client_proto_files:
                data = torch.load(p_file, map_location="cpu", weights_only=False)
                mod = data["modality"]
                protos = data["prototypes"]
                counts = data["counts"]

                if mod not in modality_sums:
                    modality_sums[mod] = {}
                    modality_counts[mod] = {}

                for c, p in protos.items():
                    n = counts.get(c, 0)
                    if n <= 0:
                        continue
                    p_norm = F.normalize(p.float(), p=2, dim=0, eps=1e-8)
                    weighted = p_norm * float(n)

                    if c not in modality_sums[mod]:
                        modality_sums[mod][c] = weighted.clone()
                        modality_counts[mod][c] = n
                    else:
                        modality_sums[mod][c] += weighted
                        modality_counts[mod][c] += n

            # Normalize aggregated modality prototypes to unit hypersphere
            new_masters: Dict[str, Dict[int, torch.Tensor]] = {}
            for mod, c_dict in modality_sums.items():
                new_masters[mod] = {}
                for c, p_sum in c_dict.items():
                    tot = modality_counts[mod][c]
                    if tot > 0:
                        new_masters[mod][c] = F.normalize(p_sum / float(tot), p=2, dim=0, eps=1e-8)

            self.master_prototypes = new_masters
            self.modality_counts = modality_counts

            print(f"[Fed-CAMP Server Round {server_round}] Updated Modality Prototypes for: {list(self.master_prototypes.keys())}")

        train_losses = [
            float(msg.content["metrics"]["train_loss"])
            for msg in valid_replies
            if "train_loss" in msg.content["metrics"]
        ]
        avg_loss = sum(train_losses) / len(train_losses) if train_losses else 0.0

        return ArrayRecord(aggregated_state), {"train_loss": avg_loss}
