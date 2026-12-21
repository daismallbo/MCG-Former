"""Prepared discharge records, causal history windows, and masked training targets."""
from dataclasses import dataclass
import numpy as np
from .protocol import EXPECTED_EOL, FOLDS, STARTS


@dataclass(frozen=True)
class Cell:
    name: str
    cycles: np.ndarray
    soh: np.ndarray

    @property
    def eol(self):
        return len(self.soh)


def load_cells(root, dataset):
    cells = {}
    for name in FOLDS[dataset]:
        path = root / dataset / (name + ".npz")
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Prepare the data as described in README.md.")
        with np.load(path, allow_pickle=False) as raw:
            x = raw["features"]
            if dataset == "nasa":
                eol = int(raw["eol"].item())
                s = raw["soh"]
            else:
                capacity = raw["capacity_ah"]
                below = capacity <= 0.880
                hits = np.flatnonzero(below[:-1] & below[1:])
                if not len(hits) or int(raw["eol_cycle"].item()) != hits[0] + 1:
                    raise ValueError(f"{name}: inconsistent CALCE EOL")
                eol = int(hits[0] + 1)
                s = capacity / 1.10
        dim = 4 if dataset == "nasa" else 3
        if (eol != EXPECTED_EOL[name] or eol <= max(STARTS[dataset]) or len(s) < eol
                or s.ndim != 1 or x.shape != (len(s), 100, dim)
                or not np.isfinite(x).all() or not np.isfinite(s).all()):
            raise ValueError(f"{name}: check preprocessing, shape and EOL ({eol})")
        cells[name] = Cell(name, x[:eol].astype(np.float32), s[:eol].astype(np.float32))
    return cells


def build_handcrafted_features(history_soh):
    history_soh = np.asarray(history_soh, dtype=np.float32)
    recent_5 = history_soh[-5:] if len(history_soh) >= 5 else history_soh
    recent_10 = history_soh[-10:] if len(history_soh) >= 10 else history_soh

    return np.array([
        history_soh[-1],
        (recent_5[-1] - recent_5[0]) / max(1, len(recent_5) - 1),
        (recent_10[-1] - recent_10[0]) / max(1, len(recent_10) - 1),
        recent_5[0] - recent_5[-1],
        recent_10[0] - recent_10[-1],
        float(np.std(recent_5)),
        float(np.std(recent_10)),
    ], dtype=np.float32)


def left_pad_window(cycles, soh, end_idx, win_len):
    if end_idx >= win_len:
        hist_cycles = cycles[end_idx - win_len:end_idx]
        hist_soh = soh[end_idx - win_len:end_idx]
    else:
        pad_len = win_len - end_idx
        cycle_pad = np.repeat(cycles[:1], pad_len, axis=0)
        soh_pad = np.repeat(soh[:1], pad_len, axis=0)
        hist_cycles = np.concatenate([cycle_pad, cycles[:end_idx]], axis=0)
        hist_soh = np.concatenate([soh_pad, soh[:end_idx]], axis=0)

    return hist_cycles.astype(np.float32), hist_soh.astype(np.float32)


def build_train_sample(cycles, soh, idx, config):
    hist_cycles, hist_soh = left_pad_window(cycles, soh, idx, config.TRAIN_WINDOW_L)

    future = soh[idx: idx + config.WINDOW_H]
    valid_h = min(config.WINDOW_H, max(0, len(soh) - idx))

    if len(future) < config.WINDOW_H:
        pad_val = future[-1] if len(future) > 0 else soh[-1]
        future = np.concatenate(
            [future, np.full(config.WINDOW_H - len(future), pad_val, dtype=np.float32)],
            axis=0
        )

    future = future.astype(np.float32)
    traj_mask = np.zeros(config.WINDOW_H, dtype=np.float32)
    traj_mask[:valid_h] = 1.0

    true_rul = len(soh) - idx
    handcrafted = build_handcrafted_features(hist_soh)

    return {
        "hist_cycles": hist_cycles,
        "hist_soh": hist_soh,
        "future_soh": future,
        "future_mask": traj_mask,
        "rul": np.array([true_rul], dtype=np.float32),
        "handcrafted": handcrafted,
    }


def make_loader(batteries, cfg):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    # Window targets and handcrafted features are deterministic. Cache them once per fit.
    keys = ("hist_cycles", "hist_soh", "future_soh", "future_mask", "rul", "handcrafted")
    samples = [
        build_train_sample(cell.cycles, cell.soh, end, cfg)
        for cell in batteries
        for end in range(5, len(cell.soh) - 5)
    ]
    tensors = [torch.from_numpy(np.stack([sample[key] for sample in samples])) for key in keys]
    return DataLoader(TensorDataset(*tensors), batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)
