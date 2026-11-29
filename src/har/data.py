"""Download, load, split, normalize and sanity-check the UCI HAR dataset."""
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config


# ---------------------------------------------------------------- download / load
def download_uci(raw_dir=config.RAW_DIR):
    """Download and extract the UCI HAR zip (it contains a nested zip). Returns the dataset folder."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    root = raw_dir / config.DATASET_FOLDER
    if (root / "train").exists():
        return root
    zpath = raw_dir / "uci_har.zip"
    if not zpath.exists():
        print("Downloading UCI HAR (~60 MB) ...")
        urllib.request.urlretrieve(config.UCI_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw_dir)
    inner = raw_dir / "UCI HAR Dataset.zip"
    if inner.exists():
        with zipfile.ZipFile(inner) as z:
            z.extractall(raw_dir)
    return root


def load_split(root, split):
    """Raw windows (n, 128, 9), labels 0..5, subject ids and the 561 engineered features for 'train' or 'test'."""
    root = Path(root)
    X = np.stack([np.loadtxt(root / split / "Inertial Signals" / f"{s}_{split}.txt") for s in config.SIGNALS],
                 axis=-1).astype("float32")
    y = np.loadtxt(root / split / f"y_{split}.txt").astype(int) - 1          # labels 1..6 -> 0..5
    subj = np.loadtxt(root / split / f"subject_{split}.txt").astype(int)
    feats = np.loadtxt(root / split / f"X_{split}.txt").astype("float32")
    return X, y, subj, feats


def load_uci(raw_dir=config.RAW_DIR):
    """Official train (21 people) / test (9 people) arrays. Parsed text files are cached as data/raw/uci_har_arrays.npz."""
    cache = Path(raw_dir) / "uci_har_arrays.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
    else:
        root = download_uci(raw_dir)
        data = {}
        for split in ("train", "test"):
            X, y, s, F = load_split(root, split)
            data.update({f"X_{split}": X, f"y_{split}": y, f"s_{split}": s, f"F_{split}": F})
        labels = pd.read_csv(root / "activity_labels.txt", sep=r"\s+", header=None)[1].str.title().tolist()
        data["labels"] = np.array(labels)
        np.savez(cache, **data)
    data["labels"] = [str(x) for x in data["labels"]]
    return data


def check_raw(d):
    """Print and assert the integrity checks from Milestone 1 (shapes, NaNs, disjoint people, all classes present)."""
    print("Raw windows  train:", d["X_train"].shape, "| test:", d["X_test"].shape,
          "(windows, 128 timesteps = 2.56 s @ 50 Hz, 9 channels)")
    print("Engineered features train/test:", d["F_train"].shape, d["F_test"].shape)
    print("Labels:", d["labels"])
    print("Train subjects:", sorted(int(x) for x in set(d["s_train"])), f"({len(set(d['s_train']))})")
    print("Test subjects :", sorted(int(x) for x in set(d["s_test"])), f"({len(set(d['s_test']))})")
    if config.STRICT_CHECKS:
        assert d["X_train"].shape == config.EXPECTED_SHAPES["train"]
        assert d["X_test"].shape == config.EXPECTED_SHAPES["test"]
    assert d["X_train"].shape[1:] == d["X_test"].shape[1:] == (128, 9)
    assert set(d["s_train"]).isdisjoint(set(d["s_test"])), "subject leakage between train and test!"
    assert not np.isnan(d["X_train"]).any() and not np.isnan(d["X_test"]).any()
    assert set(d["y_train"]) == set(d["y_test"]) == set(range(config.N_CLASSES))
    print("NaNs: 0 | train/test subjects disjoint: True")
    counts = pd.DataFrame({"train": np.bincount(d["y_train"], minlength=6), "test": np.bincount(d["y_test"], minlength=6)},
                          index=d["labels"])
    print(counts.to_string())


# ---------------------------------------------------------------- splitting
def round1_split(y, groups, seed=config.SEED):
    """Hold out whole people for validation (windows overlap 50%, so a random split would leak)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=config.VAL_FRACTION, random_state=seed)
    tr_i, va_i = next(gss.split(np.zeros(len(y)), y, groups=groups))
    return tr_i, va_i


def person_folds(y, groups, n_splits=config.N_FOLDS):
    """Person-wise K-fold: every training person is in validation exactly once."""
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=groups))
    for a, b in folds:
        assert set(groups[a]).isdisjoint(set(groups[b]))
    return folds


# ---------------------------------------------------------------- normalization (training statistics only)
def channel_stats(X):
    """Per-channel mean/std over all windows and timesteps of the TRAINING data."""
    return X.mean(axis=(0, 1)), X.std(axis=(0, 1))


def feature_stats(F):
    return F.mean(0), F.std(0) + 1e-6


def standardize(X, mu, sd):
    return (X - mu) / sd


# ---------------------------------------------------------------- leakage checks
def shared_windows(A, B):
    """Number of byte-identical windows appearing in both arrays."""
    ha = {hash(w.tobytes()) for w in A}
    return len(ha & {hash(w.tobytes()) for w in B})


def save_clean_splits(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print("Saved clean data:", path, f"({path.stat().st_size / 1e6:.1f} MB)")
