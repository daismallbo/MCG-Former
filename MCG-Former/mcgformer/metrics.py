"""Scoring the direct RUL output and the auxiliary SOH trajectory."""
import numpy as np


def score(cell, start, raw_rul, curve):
    curve = np.asarray(curve, dtype=np.float32)
    if (curve.shape != (180,) or not np.isfinite(curve).all()
            or not np.isfinite(raw_rul) or np.any(np.diff(curve) > 1e-6)):
        raise ValueError("Invalid forecast or RUL")
    if not 0 < start < cell.eol:
        raise ValueError("Prediction start outside the usable interval")
    # No clipping to the reference lifetime. Round only after ensembling.
    pred = round(float(raw_rul))
    truth = cell.eol - start
    observed = cell.soh[start:start + len(curve)]
    error = curve[:len(observed)] - observed
    return dict(true_eol=cell.eol, true_rul=truth, pred_rul_unrounded=float(raw_rul),
                pred_rul=pred, ae=abs(pred - truth), scored_steps=len(error),
                rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))


def average(outputs):
    points, curves = zip(*outputs)
    return float(np.mean(points)), np.mean(np.stack(curves), axis=0)
