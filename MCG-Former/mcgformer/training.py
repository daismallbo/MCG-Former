"""Train on the inner training cells and select solely on the validation cell."""
import random
from itertools import islice

import numpy as np
import torch

from .data import build_handcrafted_features, left_pad_window, make_loader
from .losses import total_loss
from .metrics import average, score
from .model import MCGFormerRULNet
from .protocol import improved


@torch.no_grad()
def predict(models, cell, start, cfg, device):
    cycles, soh = left_pad_window(cell.cycles, cell.soh, start, cfg.TRAIN_WINDOW_L)
    history = (cycles, soh, build_handcrafted_features(soh))
    inputs = [torch.from_numpy(x).unsqueeze(0).to(device) for x in history]
    outputs = []
    for model in models:
        out = model.eval()(*inputs)
        outputs.append((out["rul_pred"].item(), out["future_traj"][0].cpu().numpy()))
    return average(outputs)


def fit(model, training, validation, starts, cfg, device, smoke):
    loader = make_loader(training, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.MIN_LR)
    best = best_state = None
    best_epoch = 0
    for epoch in range(1, (1 if smoke else cfg.EPOCHS) + 1):
        model.train()
        for batch in (islice(loader, 2) if smoke else loader):
            x, s, target, mask, rul, stats = [a.to(device) for a in batch]
            optimizer.zero_grad()
            out = model(x, s, stats)
            loss, _ = total_loss(out, rul, target, mask, cfg)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.CLIP_GRAD_NORM,
                                           error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        rows = [score(validation, t, *predict([model], validation, t, cfg, device))
                for t in starts]
        key = tuple(float(np.mean([r[k] for r in rows])) for k in ("ae", "rmse", "mae"))
        if improved(key, best, cfg.MIN_DELTA):
            best = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"    epoch {epoch:3} | best {best_epoch:3} | val AE {best[0]:.3f}", flush=True)
        if epoch >= cfg.WARMUP and epoch - best_epoch >= cfg.PATIENCE:
            break
    return dict(state=best_state, best_epoch=best_epoch, epochs=epoch,
                val_ae=best[0], val_rmse=best[1], val_mae=best[2])


def get_model(training, validation, starts, cfg, device, seed, path, identity, mode):
    """Resume at completed folds. A test invocation may never fit a missing model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = MCGFormerRULNet(cfg).to(device)
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Checkpoint metadata mismatch: {path}")
        source = "checkpoint"
    else:
        if mode == "test":
            raise FileNotFoundError(f"Missing {path}. Run train first or specify the correct output root.")
        saved = fit(model, training, validation, starts, cfg, device, mode == "smoke")
        saved["identity"] = identity
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(saved, tmp)
        tmp.replace(path)
        source = "trained"
    model.load_state_dict(saved.pop("state"), strict=True)
    saved.pop("identity")
    return model.eval(), dict(**saved, source=source)
