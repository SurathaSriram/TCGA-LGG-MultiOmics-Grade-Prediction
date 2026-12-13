import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .settings import MODALITIES, DEVICE
from .training import fit_model, predict_individual, classification_metrics
from .data import prepare_training, transform_rows

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def feature_config(base_config, count):
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Feature count must be a positive integer")
    config = deepcopy(base_config)
    config["max_features"] = {name: int(count) for name in MODALITIES}
    return config

def save_features(processors, frames, folder, tag):
    rows = []
    for name, prep in processors.items():
        pd.Series(prep.columns_, name="feature").to_csv(folder / f"{tag}_{name}_features.csv", index=False)
        rows.append({"run": tag, "modality": name, "requested": prep.max_features,
                     "input_features": frames[name].shape[1],
                     "excluded_all_missing": prep.n_all_missing_,
                     "selected_features": len(prep.columns_)})
    return rows

def prediction_frame(metadata, probabilities):
    result = metadata.copy()
    result["prob_grade_III"] = probabilities[:, 1]
    result["prediction"] = probabilities.argmax(axis=1)
    return result

def evaluate_cv(frames, metadata, fold_ids, config, output_dir):
    """Fit all preprocessing and graph weights using fold training rows only."""
    output_dir.mkdir(parents=True, exist_ok=False)
    labels = metadata["label"].to_numpy(dtype=np.int64)
    folds = metadata["fold"].to_numpy()
    oof = np.full((len(metadata), 2), np.nan, dtype=np.float32)
    coverage = np.zeros(len(metadata), dtype=int)
    records, feature_records = [], []
    write_json(output_dir / "config.json", config)
    for fold in fold_ids:
        train_rows, val_rows = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        processors, train_xs = prepare_training(frames, train_rows, config)
        val_xs = transform_rows(frames, val_rows, processors)
        tag = f"fold_{fold}"
        print(f"{output_dir.name}/{tag}: selected dimensions {[x.shape[1] for x in train_xs]}")
        model, graphs, history = fit_model(train_xs, labels[train_rows], config,
                                          config["seed"] + int(fold), tag)
        probabilities = predict_individual(model, train_xs, graphs, val_xs, config["k_neighbors"])
        oof[val_rows] = probabilities
        coverage[val_rows] += 1
        record = {"Fold": int(fold), "N_train": len(train_rows), "N_val": len(val_rows),
                  **classification_metrics(labels[val_rows], probabilities),
                  **{f"alpha_{name}": value for name, value in model.graph_mix_weights().items()}}
        records.append(record)
        feature_records.extend(save_features(processors, frames, output_dir, tag))
        pd.DataFrame(history).to_csv(output_dir / f"{tag}_history.csv", index=False)
        pd.DataFrame(records).to_csv(output_dir / "cv_metrics.csv", index=False)
        print(record)
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    if not (coverage == 1).all() or not np.isfinite(oof).all():
        raise RuntimeError("Every dev patient must receive exactly one finite OOF prediction")
    results = pd.DataFrame(records)
    prediction_frame(metadata, oof).to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(feature_records).to_csv(output_dir / "feature_counts.csv", index=False)
    results[["Accuracy", "Macro_F1", "AUROC"]].agg(["mean", "std"]).to_csv(output_dir / "cv_summary.csv")
    summary = {}
    for metric in ("Accuracy", "Macro_F1", "AUROC"):
        summary[f"CV_{metric}_mean"] = float(results[metric].mean())
        summary[f"CV_{metric}_std"] = float(results[metric].std())
    summary.update({f"OOF_{k}": v for k, v in classification_metrics(labels, oof).items()})
    write_json(output_dir / "summary.json", summary)
    return summary
