"""Step 4 (Milestone 2) — experiments (analysis only; nothing here chooses the final model).

Exp 1: which sensor matters?  accelerometer only vs gyroscope only vs both
Exp 2: how much time does the network need?  0.64 s vs 1.28 s vs 1.92 s vs 2.56 s windows
Models: 1D-CNN and GRU, trained on all 21 people for the CV-chosen number of epochs, tested on 9 unseen people.

Requires outputs/results_cv_summary.csv from step 3.
Run:  python scripts/04_experiments.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from har import config, data, plots  # noqa: E402
from har.evaluation import per_class_recall, scores  # noqa: E402
from har.training import final_epochs, fit_fixed_epochs, predict_classes  # noqa: E402


def main():
    cv_path = config.OUTPUT_DIR / "results_cv_summary.csv"
    if not cv_path.exists():
        sys.exit("Run scripts/03_round2_cv.py first (needs results_cv_summary.csv).")
    cv_summary = pd.read_csv(cv_path, index_col=0)

    d = data.load_uci()
    labels, y, y_te = d["labels"], d["y_train"], d["y_test"]
    mu, sd = data.channel_stats(d["X_train"])
    XA, XT = data.standardize(d["X_train"], mu, sd), data.standardize(d["X_test"], mu, sd)

    rows, t0 = [], time.time()
    for kind in config.EXP_MODELS:
        ep = final_epochs(cv_summary.loc[kind, "median_best_epoch"])
        for exp, grid in [("sensors", config.SENSOR_SETS), ("window", config.WINDOW_LENGTHS)]:
            for name, sel in grid.items():
                Xa = XA[:, :, sel] if exp == "sensors" else XA[:, :sel, :]
                Xt = XT[:, :, sel] if exp == "sensors" else XT[:, :sel, :]
                for seed in config.SEEDS:
                    p = predict_classes(fit_fixed_epochs(kind, Xa, y, epochs=ep, seed=seed), Xt)
                    sc = scores(y_te, p)
                    rows.append({"experiment": exp, "setting": name, "model": kind, "seed": seed, "test_acc": sc["acc"],
                                 "test_macroF1": sc["macro_f1"], **per_class_recall(y_te, p, labels)})
                dk = pd.DataFrame([r for r in rows if r["model"] == kind and r["setting"] == name])
                print(f"{kind:7s} {exp:8s} {name:26s} acc {dk.test_acc.mean():.4f} ± {dk.test_acc.std():.4f} | "
                      f"F1 {dk.test_macroF1.mean():.4f} | {time.time() - t0:.0f}s")

    exp_df = pd.DataFrame(rows)
    exp_df.to_csv(config.OUTPUT_DIR / "results_experiments_by_seed.csv", index=False)
    keys = ["experiment", "setting", "model"]
    exp_sum = exp_df.groupby(keys, sort=False).mean(numeric_only=True).drop(columns="seed").round(4)
    exp_sum["test_acc_std"] = exp_df.groupby(keys, sort=False).test_acc.std().round(4)
    exp_sum.to_csv(config.OUTPUT_DIR / "results_experiments_summary.csv")
    print("\n" + exp_sum[["test_acc", "test_acc_std", "test_macroF1"]].to_string())

    plots.experiments(exp_sum, config.FIG_DIR / "experiments.png")
    rec = exp_sum.xs(("sensors", "1D-CNN"), level=(0, 2))[[f"recall_{lab}" for lab in labels]].loc[list(config.SENSOR_SETS)]
    rec.columns = labels
    plots.sensor_recall(rec, config.FIG_DIR / "experiment_sensor_recall.png")


if __name__ == "__main__":
    main()
