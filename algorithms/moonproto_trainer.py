"""
MOON + Prototype trainer (Option A) built on BaseTrainer.

    loss = criterion(logits, y) + mu * L_MOON + lam * lam_scale * L_proto

BaseTrainer.compute_loss() only receives the logits, so this trainer uses forward hooks to
grab (a) the input images and (b) the feature vector z of the local model. It then runs the
frozen global model and the previous-round local model on the same images to get z_glob / z_prev.

Feature z = the clean embedding the classifier sees: the input of the last nn.Linear, taken
BEFORE a Dropout that directly precedes it (so train-mode z matches the eval-mode z of the
frozen models and of the prototypes). Pass feature_layer="<module name>" to use that module's
output (flattened) instead.

kwargs (all optional):
    mu=1.0, lam=1.0, tau=0.5, proto_tau=None, proto_mode="contrastive" | "mse"
    global_protos:   Tensor [C, d] from the server (None in early rounds -> proto term off)
    proto_mask:      BoolTensor [C], True where the global prototype exists
    prev_state_dict: this client's model state_dict from its previous round
                     (None -> global model used as z_prev, as in the MOON paper's first round)
    lam_scale:       multiplier on lam for warm-up (see warmup_scale in moon_proto_loss.py)
    feature_layer:   name from model.named_modules() to take z from
    num_classes:     needed only if it can't be read from the last Linear's out_features

After train():
    trainer.local_proto_sums   [C, d]  -> send to server
    trainer.local_proto_counts [C]     -> send to server
    trainer.next_prev_state            -> store and pass back as prev_state_dict next round
Server side: moon_proto_loss.aggregate_protos(list_of_sums, list_of_counts) -> (protos, mask)
"""

import copy
import torch

from utils.prototype_helper import find_feature_capture_layer, find_last_linear
from .base_trainer import BaseTrainer
from .moon_proto_loss import MoonProtoLoss


class _FeatureTap:
    """Records the model's input batch and its feature vector z on every forward pass."""

    def __init__(self, model, feature_layer=None):
        self.x, self.z = None, None
        self.handles = [model.register_forward_pre_hook(self._grab_input)]

        if feature_layer is not None:
            modules = dict(model.named_modules())
            if feature_layer not in modules:
                raise ValueError(f"feature_layer '{feature_layer}' not found in model.named_modules().")
            self.handles.append(modules[feature_layer].register_forward_hook(self._grab_output))
        else:
            # Skips moon_projector; hooks the Dropout before the last Linear when present.
            _, layer = find_feature_capture_layer(model)
            self.handles.append(layer.register_forward_pre_hook(self._grab_layer_input))

    def _grab_input(self, module, args):
        self.x = args[0]

    def _grab_output(self, module, args, output):
        self.z = torch.flatten(output, 1)

    def _grab_layer_input(self, module, args):
        self.z = torch.flatten(args[0], 1)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class MoonProtoTrainer(BaseTrainer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = MoonProtoLoss(
            mu=kwargs.get("mu", 1.0),
            lam=kwargs.get("lam", 1.0),
            tau=kwargs.get("tau", 0.5),
            proto_tau=kwargs.get("proto_tau"),
            proto_mode=kwargs.get("proto_mode", "contrastive"),
        )
        self.lam_scale = float(kwargs.get("lam_scale", 1.0))
        self.feature_layer = kwargs.get("feature_layer")
        self.global_protos = kwargs.get("global_protos")
        self.proto_mask = kwargs.get("proto_mask")
        self.prev_state_dict = kwargs.get("prev_state_dict")
        self.num_classes = kwargs.get("num_classes")

        self._taps = []
        self.local_tap = self.global_tap = self.prev_tap = None
        self.global_model = self.prev_model = None
        self.local_proto_sums = self.local_proto_counts = None
        self.next_prev_state = None

        self._sum_ce = self._sum_moon = self._sum_proto = 0.0
        self._n_batches = 0

    # ------------------------------------------------------------------ hooks
    def _clear_taps(self):
        for t in self._taps:
            t.remove()
        self._taps = []

    def on_train_start(self, model):
        self._clear_taps()
        self._sum_ce = self._sum_moon = self._sum_proto = 0.0
        self._n_batches = 0

        # Snapshot BEFORE adding hooks so the copies don't inherit the local model's hooks.
        # At this point `model` holds the global weights sent by the server.
        self.global_model = copy.deepcopy(model)
        self.prev_model = copy.deepcopy(model)
        if self.prev_state_dict is not None:
            self.prev_model.load_state_dict(self.prev_state_dict)
        for m in (self.global_model, self.prev_model):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

        self.local_tap = _FeatureTap(model, self.feature_layer)
        self.global_tap = _FeatureTap(self.global_model, self.feature_layer)
        self.prev_tap = _FeatureTap(self.prev_model, self.feature_layer)
        self._taps = [self.local_tap, self.global_tap, self.prev_tap]

        if self.num_classes is None:
            if self.global_protos is not None:
                self.num_classes = self.global_protos.size(0)
            else:
                self.num_classes = find_last_linear(model)[1].out_features

    # ------------------------------------------------------------------ loss
    def compute_loss(self, model, outputs, labels, criterion) -> torch.Tensor:
        x, z = self.local_tap.x, self.local_tap.z
        if z is None:
            raise RuntimeError("MoonProtoTrainer could not capture features from the local model.")
        device = z.device

        loss_ce = criterion(outputs, labels)
        loss = loss_ce
        moon_val = proto_val = 0.0

        # MOON term
        if self.loss_fn.mu > 0:
            if next(self.global_model.parameters()).device != device:
                self.global_model.to(device)
                self.prev_model.to(device)
            with torch.no_grad():
                self.global_model(x)
                self.prev_model(x)
            l_moon = self.loss_fn.moon_loss(z, self.global_tap.z, self.prev_tap.z)
            loss = loss + self.loss_fn.mu * l_moon
            moon_val = l_moon.item()

        # Prototype term
        lam = self.loss_fn.lam * self.lam_scale
        if lam > 0 and self.global_protos is not None:
            protos = self.global_protos.to(device)
            mask = (self.proto_mask.to(device) if self.proto_mask is not None
                    else torch.ones(protos.size(0), dtype=torch.bool, device=device))
            l_proto = self.loss_fn.proto_loss(z, labels, protos, mask)
            loss = loss + lam * l_proto
            proto_val = l_proto.item()

        self._sum_ce += loss_ce.item()
        self._sum_moon += moon_val
        self._sum_proto += proto_val
        self._n_batches += 1
        return loss

    # ------------------------------------------------------------------ train
    def train(self, model, trainloader, epochs, lr, device, valloader=None, patience=3,
              class_weights: torch.Tensor = None):
        try:
            avg_loss = super().train(model, trainloader, epochs, lr, device,
                                     valloader=valloader, patience=patience,
                                     class_weights=class_weights)
            # Prototypes from the final (best-val, restored) local weights
            self._compute_local_protos(model, trainloader, device)
            self.next_prev_state = {k: v.detach().cpu().clone()
                                    for k, v in model.state_dict().items()}
        finally:
            self._clear_taps()           # never leave hooks on the model
            self.global_model = self.prev_model = None
        return avg_loss

    @torch.no_grad()
    def _compute_local_protos(self, model, trainloader, device):
        model.eval()
        sums = counts = None
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].long().to(device)
            model(images)
            z = self.local_tap.z.float()
            if sums is None:
                C = self.num_classes
                if C is None:
                    raise ValueError("Pass num_classes=... when using feature_layer.")
                sums = torch.zeros(C, z.size(1), device=device)
                counts = torch.zeros(C, device=device)
            sums.index_add_(0, labels, z)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float))
        self.local_proto_sums = sums.cpu() if sums is not None else None
        self.local_proto_counts = counts.cpu() if counts is not None else None

    def get_metrics(self) -> dict:
        n = max(self._n_batches, 1)
        return {
            "moonproto_ce_loss": self._sum_ce / n,
            "moonproto_moon_loss": self._sum_moon / n,
            "moonproto_proto_loss": self._sum_proto / n,
            "moonproto_lam_scale": self.lam_scale,
        }
