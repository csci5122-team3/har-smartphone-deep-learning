"""Step 3 (Milestone 2, Round 2) — model selection by 4-fold PERSON-WISE cross-validation on the 21 training people,
then retrain every candidate on all 21 people (epochs fixed from CV) and evaluate on the 9 unseen people.

The 9 test people are never used for selection. The CV winner is the final model. This is the second evaluation on the
test people (the first was at the end of Round 1), so we report both rounds.

Run:  python scripts/03_round2_cv.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har import config, data, plots  # noqa: E402
from har.evaluation import classification_report, scores  # noqa: E402
from har.models import model_inputs  # noqa: E402
from har.training import final_epochs, fit_early_stopping, fit_fixed_epochs, predict_classes  # noqa: E402


def main():
    d = data.load_uci()
    labels = d["labels"]
    X, y, s, F = d["X_train"], d["y_train"], d["s_train"], d["F_train"]
    X_te, y_te, F_te = d["X_test"], d["y_test"], d["F_test"]

    # ---------------- 4-fold person-wise cross-validation ----------------
    folds = data.person_folds(y, s)
    for i, (_, b) in enumerate(folds):
        print(f"fold {i + 1}: validation people {sorted(int(x) for x in set(s[b]))}")
    cv_rows, t0 = [], time.time()
    for kind in config.CANDIDATES:
        for i, (a, b) in enumerate(folds):
            mu, sd = data.channel_stats(X[a]); fmu, fsd = data.feature_stats(F[a])      # fold-train stats only
            Xa, Xb = data.standardize(X[a], mu, sd), data.standardize(X[b], mu, sd)
            Fa, Fb = data.standardize(F[a], fmu, fsd), data.standardize(F[b], fmu, fsd)
            _, _, r = fit_early_stopping(kind, model_inputs(kind, Xa, Fa), y[a], model_inputs(kind, Xb, Fb), y[b])
            cv_rows.append({"model": kind, "fold": i + 1, "acc": r["val_acc"], "f1": r["val_macroF1"], "best_epoch": r["best_epoch"]})
        dk = pd.DataFrame([r for r in cv_rows if r["model"] == kind])
        print(f"{kind:42s} CV acc {dk.acc.mean():.4f} ± {dk.acc.std():.4f} | CV macro-F1 {dk.f1.mean():.4f} | "
              f"folds {np.round(dk.acc.values, 3)} | {time.time() - t0:.0f}s")
    cv_df = pd.DataFrame(cv_rows)
    cv_summary = cv_df.groupby("model", sort=False).agg(
        cv_acc_mean=("acc", "mean"), cv_acc_std=("acc", "std"), cv_F1_mean=("f1", "mean"),
        cv_F1_std=("f1", "std"), median_best_epoch=("best_epoch", "median")).round(4)
    best = cv_summary.cv_F1_mean.idxmax()
    print("\nCROSS-VALIDATION SUMMARY\n" + cv_summary.sort_values("cv_F1_mean", ascending=False).to_string())
    print(f"\nSelected by CV (macro-F1): {best}")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(config.OUTPUT_DIR / "results_cv_by_fold.csv", index=False)
    cv_summary.to_csv(config.OUTPUT_DIR / "results_cv_summary.csv")

    # ---------------- final retrain on all 21 people, evaluate on the 9 unseen people ----------------
    mu, sd = data.channel_stats(X); fmu, fsd = data.feature_stats(F)                  # train-only stats
    XA, XT = data.standardize(X, mu, sd), data.standardize(X_te, mu, sd)
    FA, FT = data.standardize(F, fmu, fsd), data.standardize(F_te, fmu, fsd)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final_rows, final_preds, params, epochs = [], {}, {}, {}
    for kind in config.CANDIDATES:
        epochs[kind] = ep = final_epochs(cv_summary.loc[kind, "median_best_epoch"])
        for seed in config.SEEDS:
            model = fit_fixed_epochs(kind, model_inputs(kind, XA, FA), y, epochs=ep, seed=seed)
            p = predict_classes(model, model_inputs(kind, XT, FT))
            sc = scores(y_te, p)
            final_rows.append({"model": kind, "seed": seed, "epochs": ep, "test_acc": sc["acc"], "test_macroF1": sc["macro_f1"]})
            if seed == config.SEEDS[0]:
                final_preds[kind], params[kind] = p, model.count_params()
                model.save(config.MODEL_DIR / f"{config.SLUGS[kind]}.keras")
        dk = pd.DataFrame([r for r in final_rows if r["model"] == kind])
        print(f"{kind:42s} epochs={ep:3d} | TEST acc {dk.test_acc.mean():.4f} ± {dk.test_acc.std():.4f} | "
              f"macro-F1 {dk.test_macroF1.mean():.4f}")
    final_df = pd.DataFrame(final_rows)
    r2 = cv_summary[["cv_acc_mean", "cv_acc_std", "cv_F1_mean"]].join(final_df.groupby("model", sort=False).agg(
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_F1_mean=("test_macroF1", "mean"), test_F1_std=("test_macroF1", "std"))).round(4)
    r2["params"] = [params[k] for k in r2.index]
    print("\nROUND 2 RESULTS (selection by CV only; test = 9 unseen people):\n" + r2.to_string())
    print(f"\nCV-selected model: {best} -> test acc {r2.loc[best, 'test_acc_mean']:.4f} ± {r2.loc[best, 'test_acc_std']:.4f}")
    print(classification_report(y_te, final_preds[best], target_names=labels, digits=3))
    r2.to_csv(config.OUTPUT_DIR / "results_round2_final.csv")
    final_df.to_csv(config.OUTPUT_DIR / "results_round2_test_by_seed.csv", index=False)

    # predictions + metadata for step 5 (results.json)
    np.savez(config.OUTPUT_DIR / "predictions_round2.npz", y_test=y_te,
             **{config.SLUGS[k]: v for k, v in final_preds.items()})
    with open(config.OUTPUT_DIR / "round2_meta.json", "w") as f:
        json.dump({"selected_model": best, "final_epochs": epochs,
                   "cv_folds": [sorted(int(x) for x in set(s[b])) for _, b in folds]}, f, indent=1)

    # ---------------- figures ----------------
    acc = (final_preds[best] == y_te).mean()
    plots.confusion_detail(y_te, final_preds[best], labels, f"Final model: {best}\n9 unseen people · accuracy {acc:.3f}",
                           config.FIG_DIR / "confusion_matrix_final.png", figsize=(7.8, 6.4), fixed_scale=True)
    plots.confusion_grid(y_te, final_preds, config.FIG_DIR / "confusion_matrices_round2.png", title_acc=False)
    order = r2.sort_values("test_acc_mean").index
    plots.paired_bars(order, r2.loc[order, "cv_acc_mean"], r2.loc[order, "cv_acc_std"], "4-fold person-wise CV (21 people)",
                      r2.loc[order, "test_acc_mean"], r2.loc[order, "test_acc_std"], "test (9 unseen people)",
                      "Round 2: cross-validation now predicts test performance",
                      config.FIG_DIR / "model_comparison_round2.png", ylim=(0.75, 1.0), legend_loc="upper left", figsize=(12, 4.6))


if __name__ == "__main__":
    main()
