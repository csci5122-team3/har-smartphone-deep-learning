"""Step 1 (Milestone 1) — download UCI HAR, integrity checks, person-wise validation split,
train-only normalization, leakage checks, clean data file and exploratory figures.

Run:  python scripts/01_prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har import config, data, plots  # noqa: E402


def main():
    np.random.seed(config.SEED)
    d = data.load_uci()
    data.check_raw(d)
    labels = d["labels"]

    # Validation = whole people (windows overlap 50% in time, a random split would leak near-identical windows)
    tr_i, va_i = data.round1_split(d["y_train"], d["s_train"])
    X_tr, y_tr, s_tr = d["X_train"][tr_i], d["y_train"][tr_i], d["s_train"][tr_i]
    X_va, y_va, s_va = d["X_train"][va_i], d["y_train"][va_i], d["s_train"][va_i]
    X_te, y_te, s_te = d["X_test"], d["y_test"], d["s_test"]

    # Per-channel standardization with TRAINING statistics only
    mu, sd = data.channel_stats(X_tr)
    Xn_tr, Xn_va, Xn_te = (data.standardize(X, mu, sd) for X in (X_tr, X_va, X_te))

    # ---------------- checks ----------------
    people = {"train": set(s_tr), "val": set(s_va), "test": set(s_te)}
    print({k: sorted(int(x) for x in v) for k, v in people.items()})
    assert people["train"].isdisjoint(people["val"]) and people["train"].isdisjoint(people["test"]) \
        and people["val"].isdisjoint(people["test"])
    print("People per split:", {k: len(v) for k, v in people.items()}, "| windows:", len(X_tr), len(X_va), len(X_te))
    dist = pd.DataFrame({k: np.round(np.bincount(v, minlength=6) / len(v), 3)
                         for k, v in [("train", y_tr), ("val", y_va), ("test", y_te)]}, index=labels)
    print(dist.to_string())
    print("Normalized train mean (should be ~0):", np.round(Xn_tr.mean(axis=(0, 1)), 3))
    print("Normalized train std  (should be ~1):", np.round(Xn_tr.std(axis=(0, 1)), 3))
    print("Val/test mean after train-stat normalization:", np.round(Xn_va.mean(), 3), np.round(Xn_te.mean(), 3))
    shared = (data.shared_windows(X_tr, X_va), data.shared_windows(X_tr, X_te), data.shared_windows(X_va, X_te))
    print("Identical windows shared across splits (train-val, train-test, val-test):", *shared)
    assert sum(shared) == 0

    data.save_clean_splits(config.PROCESSED_DIR / "har_clean_splits.npz",
                           X_train=Xn_tr, y_train=y_tr, subj_train=s_tr, X_val=Xn_va, y_val=y_va, subj_val=s_va,
                           X_test=Xn_te, y_test=y_te, subj_test=s_te, mean=mu, std=sd,
                           signals=np.array(config.SIGNALS), labels=np.array(labels))

    # ---------------- exploratory figures (raw, un-normalized signals for readability) ----------------
    plots.eda_signals(X_tr, y_tr, labels, config.FIG_DIR / "eda_signals_by_activity.png")
    plots.eda_splits([(f"Train ({len(people['train'])} people)", y_tr, s_tr),
                      (f"Validation ({len(people['val'])})", y_va, s_va),
                      (f"Test ({len(people['test'])} unseen)", y_te, s_te)], labels, config.FIG_DIR / "eda_splits.png")
    med = plots.eda_motion(X_tr, y_tr, labels, config.FIG_DIR / "eda_motion_by_activity.png")
    print("Median movement per activity:", med)


if __name__ == "__main__":
    main()
