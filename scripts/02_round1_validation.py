"""Step 2 (Milestone 2, Round 1) — train the five core networks with early stopping on a 5-person validation set,
3 seeds each, learning curves, then an evaluation on the 9 unseen people (the first of two; see step 3).

Round 1 showed that 5 validation people over-estimate accuracy and mis-rank models; Round 2 (step 3) fixes that.

Run:  python scripts/02_round1_validation.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from har import config, data, plots  # noqa: E402
from har.evaluation import classification_report, scores  # noqa: E402
from har.training import fit_early_stopping, predict_classes  # noqa: E402


def main():
    d = data.load_uci()
    labels = d["labels"]
    tr_i, va_i = data.round1_split(d["y_train"], d["s_train"])
    X_tr, X_va, X_te = d["X_train"][tr_i], d["X_train"][va_i], d["X_test"]
    F_tr, F_va, F_te = d["F_train"][tr_i], d["F_train"][va_i], d["F_test"]
    y_tr, y_va, y_te = d["y_train"][tr_i], d["y_train"][va_i], d["y_test"]

    # training-only statistics for both raw windows and engineered features
    mu, sd = data.channel_stats(X_tr)
    fmu, fsd = data.feature_stats(F_tr)
    Xn = [data.standardize(X, mu, sd) for X in (X_tr, X_va, X_te)]
    Fn = [data.standardize(F, fmu, fsd) for F in (F_tr, F_va, F_te)]
    data_for = lambda kind: Fn if kind.startswith("ANN (561") else Xn  # noqa: E731

    # ---------------- train: 5 models x 3 seeds, validation only ----------------
    runs, histories, rows = {}, {}, []
    for kind in config.ROUND1_MODELS:
        a, b, _ = data_for(kind)
        runs[kind] = {}
        for seed in config.SEEDS:
            model, hist, r = fit_early_stopping(kind, a, y_tr, b, y_va, seed=seed)
            runs[kind][seed] = model
            rows.append(r)
            if seed == config.SEEDS[0]:
                histories[kind] = hist
            print(f"{kind:32s} seed={seed:<4d} val_acc={r['val_acc']:.4f}  val_F1={r['val_macroF1']:.4f}  "
                  f"train_acc@best={r['train_acc@best']:.4f}  best_epoch={r['best_epoch']}/{r['epochs_run']}  "
                  f"params={r['params']:,}  {r['sec']}s")

    seed_df = pd.DataFrame(rows).round(4)
    seed_df["gap(train-val)"] = (seed_df["train_acc@best"] - seed_df["val_acc"]).round(4)
    val_summary = seed_df.groupby("model", sort=False).agg(
        val_acc_mean=("val_acc", "mean"), val_acc_std=("val_acc", "std"), val_F1_mean=("val_macroF1", "mean"),
        val_F1_std=("val_macroF1", "std"), params=("params", "first"), avg_epochs=("epochs_run", "mean")).round(4)
    print("\nVALIDATION (mean over seeds):\n" + val_summary.to_string())

    plots.learning_curves(histories, config.FIG_DIR / "learning_curves.png")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUT_DIR / "history_round1.json", "w") as f:
        json.dump({k: {m: [float(v) for v in vals] for m, vals in h.items()} for k, h in histories.items()}, f)

    # ---------------- Round 1 test on the 9 unseen people (nothing is tuned on these scores) ----------------
    test_rows, preds = [], {}
    for kind in config.ROUND1_MODELS:
        _, _, c = data_for(kind)
        for seed, model in runs[kind].items():
            p = predict_classes(model, c)
            if seed == config.SEEDS[0]:
                preds[kind] = p
            s = scores(y_te, p)
            test_rows.append({"model": kind, "seed": seed, "test_acc": s["acc"], "test_macroF1": s["macro_f1"]})
    test_df = pd.DataFrame(test_rows)
    summary = val_summary[["val_acc_mean", "val_acc_std"]].join(test_df.groupby("model", sort=False).agg(
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_F1_mean=("test_macroF1", "mean"), test_F1_std=("test_macroF1", "std"))).round(4)
    summary["params"] = val_summary["params"]
    print("\nFINAL COMPARISON (mean ± std over seeds; test = 9 people never seen in training or tuning):")
    print(summary.to_string())

    best = summary["val_acc_mean"].idxmax()               # chosen on VALIDATION, not test
    print(f"\nBest model by validation: {best}")
    print(classification_report(y_te, preds[best], target_names=labels, digits=3))

    plots.confusion_grid(y_te, preds, config.FIG_DIR / "confusion_matrices_all.png", title_acc=True)
    plots.confusion_detail(y_te, preds[best], labels, f"{best} on 9 unseen people (test)",
                           config.FIG_DIR / "confusion_matrix_best.png")
    plots.paired_bars(config.ROUND1_MODELS, summary.val_acc_mean, summary.val_acc_std, "validation (5 people)",
                      summary.test_acc_mean, summary.test_acc_std, "test (9 unseen people)",
                      "Accuracy by architecture (mean ± std over 3 seeds)", config.FIG_DIR / "model_comparison.png",
                      ylim=(0.85, 1.0), legend_loc="lower right", figsize=(10, 4.2))

    summary.to_csv(config.OUTPUT_DIR / "results_model_comparison.csv")
    test_df.to_csv(config.OUTPUT_DIR / "results_test_by_seed.csv", index=False)
    seed_df.to_csv(config.OUTPUT_DIR / "results_val_by_seed.csv", index=False)
    print("Saved Round 1 CSVs to", config.OUTPUT_DIR)


if __name__ == "__main__":
    main()
