"""Figures from the notebook, saved to outputs/figures/ instead of shown inline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402
from .evaluation import confusion_matrix, normalized_confusion  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
ACTIVITY_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
SPLIT_COLORS = ["#3366cc", "#ff9900", "#109618"]           # train / validation / test
VAL_COLOR, TEST_COLOR = "#ff9900", "#109618"


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path.relative_to(config.PROJECT_ROOT) if config.PROJECT_ROOT in path.parents else path)


# ---------------------------------------------------------------- exploratory data analysis
def eda_signals(X_raw, y, labels, path):
    """One raw 2.56 s window per activity: total acceleration and gyroscope."""
    t = np.arange(X_raw.shape[1]) / config.SAMPLING_HZ
    fig, ax = plt.subplots(6, 2, figsize=(13, 13), sharex=True)
    for k, lab in enumerate(labels):
        idx = np.where(y == k)[0]
        w = X_raw[idx[min(10, len(idx) - 1)]]
        for j, c in enumerate("xyz"):
            ax[k, 0].plot(t, w[:, 6 + j], label=f"acc {c}")
            ax[k, 1].plot(t, w[:, 3 + j], label=f"gyro {c}")
        ax[k, 0].set_ylabel(lab.replace("_", "\n"), rotation=0, ha="right", va="center", fontsize=10,
                            color=ACTIVITY_COLORS[k], fontweight="bold")
    ax[0, 0].set_title("Total acceleration (g)"); ax[0, 1].set_title("Gyroscope (rad/s)")
    ax[0, 0].legend(ncol=3, fontsize=8); ax[0, 1].legend(ncol=3, fontsize=8)
    ax[5, 0].set_xlabel("seconds"); ax[5, 1].set_xlabel("seconds")
    fig.suptitle("One 2.56-second window of raw sensor data per activity", y=1.0, fontsize=13)
    fig.tight_layout()
    _save(fig, path)


def eda_splits(splits, labels, path):
    """splits = [(name, y, subjects), ...] for train / validation / test."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
    cnt = pd.DataFrame({n: np.bincount(y, minlength=6) for n, y, _ in splits}, index=labels)
    cnt.plot.bar(ax=ax[0], rot=20, color=SPLIT_COLORS)
    ax[0].set_title("Windows per activity and split"); ax[0].set_ylabel("windows")
    short = ["Train", "Validation", "Test"]
    per = pd.concat([pd.DataFrame({"person": s, "split": n}) for n, (_, _, s) in zip(short, splits)])
    pc = per.groupby(["person", "split"]).size().unstack(fill_value=0)[short]
    pc.plot.bar(ax=ax[1], stacked=True, width=0.85, color=SPLIT_COLORS, rot=0)
    ax[1].set_title("Windows per person (each person is in exactly one split)"); ax[1].set_xlabel("person id")
    fig.tight_layout()
    _save(fig, path)


def eda_motion(X_raw, y, labels, path):
    """Std of acceleration magnitude per window, by activity. Returns the medians."""
    mag = np.sqrt((X_raw[:, :, 6:9] ** 2).sum(-1)).std(1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([mag[y == k] for k in range(6)], showfliers=False, patch_artist=True, boxprops=dict(facecolor="#c6dbef"))
    ax.set_xticks(range(1, 7), [lab.replace("_", "\n") for lab in labels])
    ax.set_ylabel("variation of acceleration (g)")
    ax.set_title("Moving activities vary a lot; sitting / standing / laying barely move")
    fig.tight_layout()
    _save(fig, path)
    return {lab: round(float(np.median(mag[y == k])), 4) for k, lab in enumerate(labels)}


# ---------------------------------------------------------------- training diagnostics
def learning_curves(histories, path):
    """histories = {model name: keras History.history dict}."""
    n = len(histories)
    fig, ax = plt.subplots(2, n, figsize=(4.4 * n, 7.5), squeeze=False)
    for j, (k, h) in enumerate(histories.items()):
        e = np.arange(1, len(h["loss"]) + 1)
        b = int(np.argmin(h["val_loss"])) + 1
        ax[0, j].plot(e, h["loss"], label="train"); ax[0, j].plot(e, h["val_loss"], label="validation")
        ax[1, j].plot(e, h["accuracy"], label="train"); ax[1, j].plot(e, h["val_accuracy"], label="validation")
        for r in (0, 1):
            ax[r, j].axvline(b, ls="--", c="gray", lw=1)
        ax[0, j].set_title(k, fontsize=11); ax[1, j].set_xlabel("epoch"); ax[1, j].set_ylim(0.6, 1.0)
    ax[0, 0].set_ylabel("loss"); ax[1, 0].set_ylabel("accuracy"); ax[0, 0].legend()
    fig.suptitle("Learning curves (dashed line = epoch restored by early stopping)", fontsize=13)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- confusion matrices
def confusion_grid(y_true, preds, path, title_acc=True):
    """Small count matrices side by side; preds = {model name: predicted labels}."""
    n = len(preds)
    fig, ax = plt.subplots(1, n, figsize=(5 * n if title_acc else 4.3 * n, 5 if title_acc else 4.3), squeeze=False)
    ax = ax[0]
    for j, (k, p) in enumerate(preds.items()):
        sns.heatmap(confusion_matrix(y_true, p, labels=range(6)), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[j],
                    xticklabels=config.SHORT_LABELS, yticklabels=config.SHORT_LABELS)
        title = k.replace(" (", "\n(")
        if title_acc:
            title = f"{k}\nacc {(np.asarray(p) == y_true).mean():.3f}"
        ax[j].set_title(title, fontsize=11 if title_acc else 10); ax[j].set_xlabel("predicted")
        ax[j].set_ylabel("true" if j == 0 else "")
    fig.tight_layout()
    _save(fig, path)


def confusion_detail(y_true, y_pred, labels, title, path, figsize=(7.5, 6.2), fixed_scale=False):
    """Colour = share of the true class, numbers = window counts."""
    cm, cmn = normalized_confusion(y_true, y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    kw = {"vmin": 0, "vmax": 1} if fixed_scale else {}
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax,
                cbar_kws={"label": "share of true class"}, **kw)
    ax.set_xlabel("predicted activity"); ax.set_ylabel("true activity"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- comparisons
def paired_bars(order, a_mean, a_std, a_label, b_mean, b_std, b_label, title, path, ylim, legend_loc, figsize):
    """Two bars per model (e.g. validation vs test), mean ± std over seeds."""
    xs = np.arange(len(order)); w = 0.38
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(xs - w / 2, a_mean, w, yerr=a_std, capsize=4, label=a_label, color=VAL_COLOR)
    ax.bar(xs + w / 2, b_mean, w, yerr=b_std, capsize=4, label=b_label, color=TEST_COLOR)
    ax.set_xticks(xs); ax.set_xticklabels([k.replace(" (", "\n(") for k in order], fontsize=9 if len(order) > 5 else 10)
    ax.set_ylim(*ylim); ax.set_ylabel("accuracy"); ax.legend(loc=legend_loc); ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


def experiments(exp_sum, path):
    """Experiment 1 (sensor subsets) and Experiment 2 (window length) test accuracy."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    for j, (exp, grid) in enumerate([("sensors", config.SENSOR_SETS), ("window", config.WINDOW_LENGTHS)]):
        xs = np.arange(len(grid)); w = 0.38
        for i, kind in enumerate(config.EXP_MODELS):
            s = exp_sum.xs((exp, kind), level=(0, 2)).loc[list(grid)]
            ax[j].bar(xs + (i - 0.5) * w, s.test_acc, w, yerr=s.test_acc_std, capsize=4, label=kind,
                      color=["#7570b3", "#1b9e77"][i])
            for x, v in zip(xs + (i - 0.5) * w, s.test_acc):
                ax[j].text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=9)
        ax[j].set_xticks(xs); ax[j].set_xticklabels(list(grid)); ax[j].set_ylim(0.3, 1.02)
        ax[j].set_ylabel("test accuracy (9 unseen people)"); ax[j].legend(loc="lower right")
    ax[0].set_title("Experiment 1 — which sensor matters?"); ax[1].set_title("Experiment 2 — how long must the phone listen?")
    fig.tight_layout()
    _save(fig, path)


def sensor_recall(recall_df, path):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    sns.heatmap(recall_df, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "recall"})
    ax.set_title("1D-CNN recall per activity by sensor set (static postures need the accelerometer = gravity)")
    fig.tight_layout()
    _save(fig, path)
