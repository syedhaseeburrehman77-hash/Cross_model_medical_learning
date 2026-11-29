from .fedavg_trainer import FedAvgTrainer
from .fedprox_trainer import FedProxTrainer
from .fedavgm_trainer import FedAvgMTrainer
from .fedadam_trainer import FedAdamTrainer
from .fedadagrad_trainer import FedAdagradTrainer
from .fedyogi_trainer import FedYogiTrainer
from .fedmedian_trainer import FedMedianTrainer
from .fednova_trainer import FedNovaTrainer
from .fedbn_trainer import FedBNTrainer
from .fedpara_trainer import FedParaTrainer
from .fedrep_trainer import FedRepTrainer
from .moon_trainer import MoonTrainer
from .fedmlb_trainer import FedMlbTrainer
from .fedper_trainer import FedPerTrainer
from .fedmeta_trainer import FedAvgMetaTrainer, FedMetaMamlTrainer, FedMetaMetaSgdTrainer
from .floco_trainer import FlocoTrainer 
from .scaffold_trainer import ScaffoldTrainer
from .fedproto_trainer import FedProtoTrainer
from .fedpac_trainer import FedPACTrainer
from .fedlc_trainer import FedLCTrainer
from .cross_modal_proto_trainer import CrossModalProtoTrainer
from .fedcm_moon_trainer import FedCMMoonTrainer
from .moonproto_trainer import MoonProtoTrainer
from .fedcamp_trainer import FedCAMPTrainer

TRAINER_REGISTRY = {
    "fedavg": FedAvgTrainer,
    "fedprox": FedProxTrainer,
    "fedavgm": FedAvgMTrainer,
    "fedadam": FedAdamTrainer,
    "fedadagrad": FedAdagradTrainer,
    "fedyogi": FedYogiTrainer,
    "fedmedian": FedMedianTrainer,
    "fednova": FedNovaTrainer,
    "fedbn": FedBNTrainer,
    "fedpara": FedParaTrainer,
    "fedrep": FedRepTrainer,
    "moon": MoonTrainer,
    "fedmlb": FedMlbTrainer,
    "fedper": FedPerTrainer,
    "fedavg_meta": FedAvgMetaTrainer,
    "fedmeta_maml": FedMetaMamlTrainer,
    "fedmeta_meta_sgd": FedMetaMetaSgdTrainer,
    "floco": FlocoTrainer, 
    "scaffold": ScaffoldTrainer,
    "fedproto": FedProtoTrainer,
    "fedpac": FedPACTrainer,
    "fedlc": FedLCTrainer,
    "fedcmproto": CrossModalProtoTrainer,
    "fedcm_moon": FedCMMoonTrainer,
    "moonproto": MoonProtoTrainer,
    "fedcamp": FedCAMPTrainer,
}


def get_trainer(algorithm: str, **kwargs):
    try:
        trainer_cls = TRAINER_REGISTRY[algorithm]
    except KeyError:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Available: {list(TRAINER_REGISTRY)}"
        )
    return trainer_cls(**kwargs)