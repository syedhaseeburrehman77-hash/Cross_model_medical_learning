"""Fed-CAMP (Federated Calibrated-Margin Adaptive Modality Prototypes) Local Trainer.

Core Formulation:
1. Logit Margin Calibration:
   L_margin = CE(logits + log(pi_k + eps), y)
   where pi_k is client's empirical class prior distribution (solves label skew).

2. Dual-Domain Hyperspherical Supervised Contrastive Prototype Alignment:
   L_proto = -log [ exp(sim(z, P_{y}^opp)/tau) / 
                   (exp(sim(z, P_{y}^opp)/tau) + sum_{j!=y} exp(sim(z, P_{j}^opp)/tau) + sum_{j!=y} exp(sim(z, P_{j}^own)/tau)) ]
   Pulls sample to opposite prototype of same class, actively repels all wrong classes (both cross-modal and within-modal).
"""

from __future__ import annotations

import copy
from typing import Dict, Mapping, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.prototype_helper import FeatureExtractor
from .base_trainer import BaseTrainer


class FedCAMPTrainer(BaseTrainer):
    """Client-side local trainer for Fed-CAMP."""

    def __init__(
        self,
        opposite_prototypes: Optional[Dict[int, torch.Tensor]] = None,
        own_modality_prototypes: Optional[Dict[int, torch.Tensor]] = None,
        class_priors: Optional[torch.Tensor] = None,
        lambda_param: float = 0.1,
        temperature: float = 0.5,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        client_id: int = 0,
        modality: str = "MRI",
        num_classes: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.opposite_prototypes = opposite_prototypes or {}
        self.own_modality_prototypes = own_modality_prototypes or {}
        self.class_priors = class_priors
        self.lambda_param = float(lambda_param)
        self.temperature = float(temperature)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.client_id = int(client_id)
        self.modality = modality
        self.num_classes = int(num_classes)

        self.last_margin_loss = 0.0
        self.last_proto_loss = 0.0

    def compute_loss(self, model: nn.Module, outputs: torch.Tensor, labels: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
        """Satisfies BaseTrainer contract."""
        return criterion(outputs, labels)

    def train(
        self,
        model: torch.nn.Module,
        trainloader,
        epochs: int,
        lr: float,
        device: torch.device,
        valloader=None,
        patience: int = 3,
        **kwargs,
    ) -> float:
        """Local training loop with Margin Calibration and Dual-Domain Prototype Contrast."""
        model.to(device)

        # 1. Prepare Bayesian Log-Priors for Logit Margin Calibration
        if self.class_priors is not None:
            priors = self.class_priors.to(device).float()
        else:
            # Fallback: compute uniform priors
            priors = torch.full((self.num_classes,), 1.0 / self.num_classes, device=device)
        log_priors = torch.log(priors.clamp(min=1e-8))

        # 2. Stage normalized prototypes on device
        opp_protos = {
            int(c): F.normalize(p.detach().float().to(device), p=2, dim=0, eps=1e-8)
            for c, p in self.opposite_prototypes.items()
        }
        own_protos = {
            int(c): F.normalize(p.detach().float().to(device), p=2, dim=0, eps=1e-8)
            for c, p in self.own_modality_prototypes.items()
        }

        # # Optimizer and feature extractor
        # optimizer = torch.optim.SGD(
        #     model.parameters(),
        #     lr=lr,
        #     momentum=self.momentum,
        #     weight_decay=self.weight_decay,
        # )

        # Optimizer and feature extractor
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=self.weight_decay,
        )

        
        val_criterion = torch.nn.CrossEntropyLoss().to(device)
        proto_extractor = FeatureExtractor(model, before_dropout=True)

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        total_loss = 0.0
        total_margin_loss = 0.0
        total_proto_loss = 0.0
        num_batches = 0

        has_prototypes = bool(opp_protos and self.lambda_param > 0.0)

        print(
            f"[Fed-CAMP Client {self.client_id} ({self.modality})] "
            f"Training {epochs} local epochs (lr={lr}, lambda={self.lambda_param}, prototypes={has_prototypes})..."
        )

        try:
            for epoch in range(1, epochs + 1):
                model.train()
                epoch_loss = 0.0
                epoch_batches = 0

                for batch in trainloader:
                    images = batch["img"].to(device)
                    labels = batch["label"].long().to(device)

                    optimizer.zero_grad()

                    # Forward pass
                    outputs = model(images)
                    if isinstance(outputs, (tuple, list)):
                        logits = outputs[0]
                    else:
                        logits = outputs

                    proto_features = proto_extractor.features

                    # ---------------------------------------------------------
                    # 1. Logit Margin Calibration (Solves Label Skew)
                    # ---------------------------------------------------------
                    adjusted_logits = logits + 0.10 * log_priors.unsqueeze(0)
                    loss_margin = F.cross_entropy(adjusted_logits, labels)

                    # ---------------------------------------------------------
                    # 2. Dual-Domain Contrastive Prototype Alignment
                    # ---------------------------------------------------------
                    loss_proto = torch.tensor(0.0, device=device)
                    if has_prototypes and proto_features is not None:
                        norm_feats = F.normalize(proto_features, p=2, dim=-1)  # [B, d]
                        batch_proto_losses = []

                        for i in range(len(labels)):
                            y_i = int(labels[i].item())
                            if y_i not in opp_protos:
                                continue

                            z_i = norm_feats[i]  # [d]

                            # Positive anchor: opposite prototype of the SAME class
                            pos_sim = torch.dot(z_i, opp_protos[y_i]) / self.temperature

                            # Negative anchors:
                            # a) Opposite prototypes of DIFFERENT classes
                            neg_sims_opp = [
                                torch.dot(z_i, p) / self.temperature
                                for c, p in opp_protos.items()
                                if c != y_i
                            ]
                            # b) Own modality prototypes of DIFFERENT classes
                            neg_sims_own = [
                                torch.dot(z_i, p) / self.temperature
                                for c, p in own_protos.items()
                                if c != y_i
                            ]

                            all_neg_sims = neg_sims_opp + neg_sims_own
                            if all_neg_sims:
                                all_logits = torch.stack([pos_sim] + all_neg_sims)
                                target = torch.tensor(0, dtype=torch.long, device=device)
                                batch_proto_losses.append(F.cross_entropy(all_logits.unsqueeze(0), target.unsqueeze(0)))
                            else:
                                # If no negatives available, fallback to distance
                                batch_proto_losses.append(1.0 - torch.dot(z_i, opp_protos[y_i]))

                        if batch_proto_losses:
                            loss_proto = torch.stack(batch_proto_losses).mean()

                    # ---------------------------------------------------------
                    # 3. Total Unified Loss
                    # ---------------------------------------------------------
                    loss = loss_margin + (self.lambda_param * loss_proto)

                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    total_margin_loss += loss_margin.item()
                    total_proto_loss += loss_proto.item()
                    num_batches += 1
                    epoch_loss += loss.item()
                    epoch_batches += 1

                # ---------------------------------------------------------
                # 4. Local Validation & Early Stopping
                # ---------------------------------------------------------
                if valloader is not None:
                    model.eval()
                    val_loss = 0.0
                    val_batches = 0

                    with torch.no_grad():
                        for batch in valloader:
                            v_imgs = batch["img"].to(device)
                            v_labels = batch["label"].to(device)
                            v_out = model(v_imgs)
                            if isinstance(v_out, (tuple, list)):
                                v_out = v_out[0]
                            val_loss += val_criterion(v_out, v_labels).item()
                            val_batches += 1

                    if val_batches > 0:
                        val_loss /= val_batches
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            best_model_state = copy.deepcopy(model.state_dict())
                            patience_counter = 0
                        else:
                            patience_counter += 1

                        if patience_counter >= patience:
                            print(f"[Fed-CAMP Client {self.client_id}] Early stopping at epoch {epoch}. Best val_loss={best_val_loss:.4f}")
                            break

            # Restore best validation checkpoint
            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            if num_batches > 0:
                self.last_margin_loss = total_margin_loss / num_batches
                self.last_proto_loss = total_proto_loss / num_batches

        finally:
            proto_extractor.remove()

        return total_loss / max(num_batches, 1)

    def get_metrics(self) -> dict:
        return {
            "fedcamp_margin_loss": self.last_margin_loss,
            "fedcamp_proto_loss": self.last_proto_loss,
        }
