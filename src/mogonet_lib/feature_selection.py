"""Train-only Welch and correlation-based mRMR feature rankings."""
import numpy as np
from scipy.stats import rankdata, ttest_ind
from sklearn.feature_selection import mutual_info_classif


def welch_order(x, y, max_features):
    """Rank by two-sided Welch p-value, preserving input order for ties."""
    with np.errstate(divide="ignore", invalid="ignore"):
        test = ttest_ind(x[y == 1], x[y == 0], axis=0, equal_var=False)
    return np.argsort(np.where(np.isfinite(test.pvalue), test.pvalue, np.inf),
                     kind="stable")[:max_features]


def mrmr_order(x, y, max_features, seed):
    """Greedy normalized-MI relevance minus mean absolute Spearman redundancy."""
    class_probs = np.unique(y, return_counts=True)[1] / len(y)
    entropy = -(class_probs * np.log(class_probs)).sum()
    if entropy <= 0:
        raise ValueError("mRMR needs both classes in the training fold.")
    relevance = np.clip(mutual_info_classif(x, y, random_state=seed) / entropy, 0, 1)
    ranks = rankdata(x, axis=0).astype(np.float32)
    ranks -= ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    ranks /= np.where(norm > 0, norm, 1)
    corr = np.abs(ranks.T @ ranks)

    selected = []
    used = np.zeros(x.shape[1], dtype=bool)
    redundancy_sum = np.zeros(x.shape[1], dtype=np.float64)
    for i in range(min(max_features, x.shape[1])):
        scores = relevance if i == 0 else relevance - redundancy_sum / i
        best = int(np.argmax(np.where(used, -np.inf, scores)))
        selected.append(best)
        used[best] = True
        redundancy_sum += corr[best]
    return np.asarray(selected, dtype=int)


def prepare_supervised(frame, train_idx, val_idx, y_train, max_features, seed):
    """Return method-specific ranked matrices, using only training rows to fit."""
    train = frame.iloc[train_idx].to_numpy(dtype=np.float64)
    val = frame.iloc[val_idx].to_numpy(dtype=np.float64)
    names = frame.columns.to_numpy()
    present = ~np.isnan(train).all(axis=0)
    train, val, names = train[:, present], val[:, present], names[present]
    medians = np.nanmedian(train, axis=0)
    train = np.where(np.isnan(train), medians, train)
    val = np.where(np.isnan(val), medians, val)

    lo = train.min(axis=0)
    span = train.max(axis=0) - lo
    usable = span > 0
    if usable.sum() < max_features:
        raise ValueError(f"Requested {max_features} features, but only {usable.sum()} are usable.")
    train, val = train[:, usable], val[:, usable]
    lo, span, names = lo[usable], span[usable], names[usable]
    rankings = {
        "t_test": welch_order(train, y_train, max_features),
        "mrmr": mrmr_order(train, y_train, max_features, seed),
    }
    return {
        method: (
            np.ascontiguousarray((train[:, cols] - lo[cols]) / span[cols], dtype=np.float32),
            np.ascontiguousarray(np.clip((val[:, cols] - lo[cols]) / span[cols], 0, 1), dtype=np.float32),
            names[cols],
        )
        for method, cols in rankings.items()
    }
