"""Step 5 (Milestone 3) — architecture diagrams + model summaries, and one results.json with every reported number
(used by the website and the slides).

Requires the outputs of steps 1-4.
Run:  python scripts/05_export_results.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from har import config, data  # noqa: E402
from har.evaluation import classification_report, confusion_matrix  # noqa: E402


def records(path, index=True):
    df = pd.read_csv(path, index_col=0 if index else None)
    return (df.reset_index() if index else df).to_dict("records")


def main():
    out = config.OUTPUT_DIR
    meta = json.loads((out / "round2_meta.json").read_text())
    best = meta["selected_model"]

    # ---------------- architecture diagrams (needs graphviz) + text summaries ----------------
    config.ARCH_DIR.mkdir(parents=True, exist_ok=True)
    for kind, name in config.ARCH_NAMES.items():
        path = config.MODEL_DIR / f"{config.SLUGS[kind]}.keras"
        if not path.exists():
            print("missing model file, skipped:", path); continue
        m = keras.models.load_model(path)
        try:
            keras.utils.plot_model(m, to_file=str(config.ARCH_DIR / f"{name}.png"), show_shapes=True,
                                   show_layer_names=False, dpi=110, rankdir="TB")
        except Exception as e:  # graphviz/pydot not installed
            print("plot_model failed for", name, "->", type(e).__name__, e)
        with open(config.ARCH_DIR / f"{name}_summary.txt", "w") as f:
            m.summary(print_fn=lambda s, **_: f.write(s + "\n"))
    print("Architecture files:", sorted(p.name for p in config.ARCH_DIR.iterdir()))

    # ---------------- results.json ----------------
    d = data.load_uci()
    labels = d["labels"]
    _, va_i = data.round1_split(d["y_train"], d["s_train"])
    preds = np.load(out / "predictions_round2.npz")
    y_te, p_best = preds["y_test"], preds[config.SLUGS[best]]
    cv_summary = pd.read_csv(out / "results_cv_summary.csv", index_col=0)

    results = {
        "team": config.TEAM,
        "dataset": "UCI HAR (Anguita et al., 2013), 30 volunteers, 6 activities, 50 Hz, 2.56 s windows, 50% overlap",
        "people": {"train_all_21": sorted(int(x) for x in set(d["s_train"])),
                   "round1_val_5": sorted(int(x) for x in set(d["s_train"][va_i])),
                   "test_9": sorted(int(x) for x in set(d["s_test"])),
                   "cv_folds": meta["cv_folds"]},
        "windows": {"train_all": int(len(d["X_train"])), "round1_train": int(len(d["X_train"]) - len(va_i)),
                    "round1_val": int(len(va_i)), "test": int(len(d["X_test"]))},
        "class_counts": {"train_all": dict(zip(labels, np.bincount(d["y_train"]).tolist())),
                         "test": dict(zip(labels, np.bincount(d["y_test"]).tolist()))},
        "labels": labels, "signals": config.SIGNALS,
        "training": {"optimizer": "Adam lr=1e-3 (ReduceLROnPlateau x0.5, patience 4 in round 1/CV)", "batch_size": config.BATCH_SIZE,
                     "early_stopping": "val_loss patience 8, restore best", "regularization": "dropout 0.3-0.4, L2 1e-4",
                     "seeds": config.SEEDS,
                     "final_epochs": {k: final for k, final in meta["final_epochs"].items()}},
        "round1_val_vs_test": records(out / "results_model_comparison.csv"),
        "round2_cv_and_test": records(out / "results_round2_final.csv"),
        "cv_by_fold": records(out / "results_cv_by_fold.csv", index=False),
        "selected_model": best,
        "cv_summary": cv_summary.reset_index().to_dict("records"),
        "final_classification_report": classification_report(y_te, p_best, target_names=labels, output_dict=True),
        "final_confusion_matrix": confusion_matrix(y_te, p_best).tolist(),
        "experiments": pd.read_csv(out / "results_experiments_summary.csv").to_dict("records"),
    }
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("results.json keys:", list(results))


if __name__ == "__main__":
    main()
