from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .settings import MODALITIES

from .paths import find_project_root


def read_splits(path):
    frame = pd.read_csv(path, dtype={"patient_id": "string", "split": "string"})
    required = {"patient_id", "label", "split", "fold"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV lacks columns: {required - set(frame.columns)}")
    frame["patient_id"] = frame["patient_id"].str.strip()
    frame["split"] = frame["split"].str.strip().str.lower()
    ids = frame["patient_id"]
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("CSV patient_id exists null / empty / duplicate values")
    if not frame["split"].isin(["dev", "test"]).all():
        raise ValueError("split have to be dev / test")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("label have to be 0 / 1")
    frame["label"] = frame["label"].astype(np.int64)
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise")
    dev = frame["split"].eq("dev")
    if not dev.any() or not (~dev).any():
        raise ValueError("dev and test must both exist")
    folds = frame.loc[dev, "fold"]
    if folds.isna().any() or not np.isfinite(folds).all() or (folds % 1 != 0).any():
        raise ValueError("dev fold must be finite integers")
    fold_ids = sorted(int(f) for f in folds.unique())
    if len(fold_ids) != 5:
        raise ValueError(f"Expected 5 folds, but got {fold_ids}")
    for fold in fold_ids:
        for subset in (dev & frame["fold"].ne(fold), dev & frame["fold"].eq(fold)):
            if set(frame.loc[subset, "label"]) != {0, 1}:
                raise ValueError(f"Fold {fold} does not have both classes in dev set")
    return frame, fold_ids

def load_frame(path, expected_ids, reference_columns=None):
    frame = pd.read_parquet(path)
    if "patient_id" in frame.columns:
        frame = frame.set_index("patient_id")
    if isinstance(frame.index, pd.MultiIndex) or frame.index.isna().any():
        raise ValueError(f"{path.name}: patient index format error or contains null values")
    frame.index = pd.Index(frame.index.astype(str).str.strip(), name="patient_id")
    if not frame.index.is_unique or (frame.index == "").any():
        raise ValueError(f"{path.name}: patient ID duplicated or empty")
    expected = pd.Index(expected_ids, name="patient_id")
    missing = expected.difference(frame.index)
    extra = frame.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"{path.name}: lacking patient IDs: {missing.tolist()[:8]}; extra: {extra.tolist()[:8]}")
    if isinstance(frame.columns, pd.MultiIndex) or frame.columns.isna().any():
        raise ValueError(f"{path.name}: feature column name format error")
    frame.columns = frame.columns.astype(str)
    if not frame.columns.is_unique or len(frame.columns) == 0:
        raise ValueError(f"{path.name}: feature columns duplicated or empty")
    if reference_columns is not None:
        reference = pd.Index(reference_columns)
        if set(frame.columns) != set(reference):
            raise ValueError(f"{path.name}: train/test feature columns mismatch")
        frame = frame.loc[:, reference]
    if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
        raise TypeError(f"{path.name}: feature columns contain non-numeric types")
    frame = frame.loc[expected].astype(np.float32)
    if np.isinf(frame.to_numpy()).any():
        raise ValueError(f"{path.name}: feature values contain positive or negative infinity (or float32 overflow)")
    return frame

class OmicsPreprocessor:
    def __init__(self, max_features=None):
        self.max_features = max_features

    def fit(self, frame):
        self.input_columns_ = frame.columns.tolist()
        if len(frame) < 2:
            raise ValueError("At least two training rows are required")
        x = frame.to_numpy(dtype=np.float64)
        valid = np.flatnonzero(~np.isnan(x).all(axis=0))
        self.n_all_missing_ = int(x.shape[1] - len(valid))
        if not len(valid):
            raise ValueError("all features are missing in training data")
        med = np.nanmedian(x[:, valid], axis=0)
        clean = np.where(np.isnan(x[:, valid]), med, x[:, valid])
        variances = clean.var(axis=0)
        usable = np.arange(len(variances))
        if not len(usable):
            raise ValueError("training data has no variable features")
        ranked = usable[np.argsort(-variances[usable], kind="stable")]
        if self.max_features is not None:
            if int(self.max_features) < 1:
                raise ValueError("max_features must be at least 1")
            ranked = ranked[:int(self.max_features)]
        self.indices_ = valid[ranked]
        self.columns_ = frame.columns[self.indices_].tolist()
        self.medians_ = med[ranked]
        selected = clean[:, ranked]
        self.minimum_ = selected.min(axis=0)
        self.span_ = selected.max(axis=0) - self.minimum_
        self.span_[self.span_ == 0] = 1.0
        return self

    def transform(self, frame):
        if frame.columns.tolist() != self.input_columns_:
            raise ValueError("Input columns do not match fitted columns")
        x = frame.iloc[:, self.indices_].to_numpy(dtype=np.float64)
        x = np.where(np.isnan(x), self.medians_, x)
        z = np.clip((x - self.minimum_) / self.span_, 0.0, 1.0).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("After preprocessing, there are still non-finite values")
        return np.ascontiguousarray(z)

    def state(self):
        return {
            "max_features": self.max_features,
            "input_columns": self.input_columns_, "columns": self.columns_,
            "indices": torch.tensor(self.indices_, dtype=torch.int64),
            "medians": torch.tensor(self.medians_, dtype=torch.float64),
            "minimum": torch.tensor(self.minimum_, dtype=torch.float64),
            "span": torch.tensor(self.span_, dtype=torch.float64),
        }

    @classmethod
    def from_state(cls, state):
        obj = cls(state["max_features"])
        obj.input_columns_ = state["input_columns"]
        obj.columns_ = state["columns"]
        for field in ("indices", "medians", "minimum", "span"):
            setattr(obj, field + "_", state[field].cpu().numpy())
        return obj

def prepare_training(frames, row_ids, config):
    processors, matrices = {}, []
    for name in MODALITIES:
        subset = frames[name].iloc[row_ids]
        prep = OmicsPreprocessor(config["max_features"][name]).fit(subset)
        processors[name] = prep
        matrices.append(prep.transform(subset))
    return processors, matrices

def transform_rows(frames, row_ids, processors):
    return [processors[name].transform(frames[name].iloc[row_ids]) for name in MODALITIES]
