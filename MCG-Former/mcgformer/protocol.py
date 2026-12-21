"""Fixed outer-fold settings from validation. All cycle numbers are one-based."""
from dataclasses import dataclass

SEEDS = (42, 123, 2024, 2025, 3407)
STARTS = {"nasa": (30, 50, 70), "calce": (300, 400, 500)}
# Cell order is part of the random seed protocol. Values are depth, k_s, k_e.
FOLDS = {
    "nasa": {"B0005": (3, 2, 1), "B0006": (2, 1, 5),
             "B0007": (6, 4, 1), "B0018": (3, 3, 2)},
    "calce": {"CS2_33": (6, 4, 1), "CS2_34": (6, 4, 3), "CS2_35": (6, 4, 4),
              "CS2_36": (6, 4, 5), "CS2_37": (6, 4, 5), "CS2_38": (6, 4, 1)}
}
# For auditing prepared inputs only. Labels always come from the dataset.
EXPECTED_EOL = dict(B0005=125, B0006=109, B0007=147, B0018=97,
                    CS2_33=547, CS2_34=524, CS2_35=592, CS2_36=534,
                    CS2_37=609, CS2_38=666)


@dataclass(frozen=True)
class Config:
    INPUT_DIM: int
    N_LAYERS: int
    TOPK_SIM: int
    TOPK_EVENT: int
    TRAIN_WINDOW_L: int = 20
    WINDOW_H: int = 180
    SHORT_H: int = 30
    CNN_DIM: int = 32
    NODE_DIM: int = 64
    MODEL_DIM: int = 96
    FFN_DIM: int = 192
    N_HEADS: int = 4
    DROPOUT: float = 0.15
    TEMPORAL_RADIUS: int = 2
    DROP_SCALE: float = 0.01
    LR: float = 3e-4
    MIN_LR: float = 1e-5
    WEIGHT_DECAY: float = 1e-4
    EPOCHS: int = 180
    BATCH_SIZE: int = 8
    CLIP_GRAD_NORM: float = 1.0
    PATIENCE: int = 30
    WARMUP: int = 30
    MIN_DELTA: float = 1e-4
    UNDER_PENALTY: float = 1.30
    RUL_LOSS_WEIGHT: float = 1.0
    TRAJ_LOSS_WEIGHT: float = 0.6
    SHORT_TRAJ_LOSS_WEIGHT: float = 0.5
    TRAJ_L1_LOSS_WEIGHT: float = 0.2
    SLOPE_LOSS_WEIGHT: float = 0.1


def config(dataset, cell):
    return Config(4 if dataset == "nasa" else 3, *FOLDS[dataset][cell])


def groups(dataset):
    starts = STARTS[dataset]
    return [(s,) for s in starts] if dataset == "nasa" else [starts]


def splits(dataset, test, base):
    names = list(FOLDS[dataset])
    outer = names.index(test)
    dev = [n for n in names if n != test]
    for inner, val in enumerate(dev):
        yield [n for n in dev if n != val], val, base + 100 * outer + 10 * inner


def improved(candidate, best, delta):
    if best is None:
        return True
    for x, y in zip(candidate, best):
        if abs(x - y) > delta:
            return x < y
    return False
