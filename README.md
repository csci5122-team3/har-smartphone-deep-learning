# What Is Your Phone Doing? — Human Activity Recognition with Neural Networks

**CSCI 5122 Neural Networks & Deep Learning · Final Project · Team 3 · University of Colorado Boulder**
Supritha Kulkarni · Ramu Kambala · Sai Aravind Nelluri

🌐 **Project website:** https://team3-har-website.vercel.app

We recognize six everyday activities (walking, walking upstairs, walking downstairs, sitting, standing, laying) from a waist-worn smartphone's accelerometer and gyroscope. We compare a feed-forward ANN, a 1D-CNN, LSTM and GRU networks, plus two blended designs, in TensorFlow/Keras. Every reported number is measured on **9 people the models never saw**.

## Key results

| | |
|---|---|
| **Final model** | Hybrid: 1D-CNN on raw signals + ANN on the 561 engineered features, chosen by person-wise cross-validation |
| **Test accuracy (9 unseen people)** | **94.2% ± 0.7** (3 seeds), macro-F1 94.2% |
| **Hardest case** | sitting ↔ standing (96 of 2,947 windows); laying is 537/537 correct |
| **Main lesson** | a 5-person validation set over-estimated accuracy by 3–8 points and mis-ranked the models; 4-fold person-wise CV fixed both |

Round 2: model selection by 4-fold person-wise CV on the 21 training people, then a single test on the 9 unseen people (mean over 3 seeds).

| Model | CV acc | Test acc | Test macro-F1 | Params |
|---|---:|---:|---:|---:|
| **Hybrid (1D-CNN raw + ANN 561 features)** | **92.8%** | **94.2%** | **94.2%** | 186K |
| ANN (561 engineered features) | 91.6% | 94.2% | 94.2% | 178K |
| 1D-CNN | 92.0% | 91.8% | 91.8% | 106K |
| CNN-GRU (blended) | 91.9% | 91.2% | 91.2% | 53K |
| GRU | 91.5% | 90.5% | 90.5% | 44K |
| LSTM | 89.1% | 90.2% | 90.3% | 57K |
| ANN (raw signals) | 90.9% | 90.1% | 90.1% | 329K |

The Hybrid and the engineered-feature ANN are tied within seed noise.

**Experiments** (1D-CNN, test accuracy):
* Accelerometer only reaches 91.0%, and both sensors reach 91.8%.
* Gyroscope only drops to 64.7%, because it cannot see gravity and so cannot tell sitting from standing.
* 0.64 s windows reach 90.6%, compared with 91.8% for 2.56 s windows.

## Repository layout

```
├── README.md
├── requirements.txt
├── notebooks/
│   └── Team3_HAR_Project.ipynb      # original Colab notebook, with all outputs
├── src/har/                         # reusable package
│   ├── config.py                    # paths, constants, hyper-parameters
│   ├── data.py                      # download, load, person-wise splits, normalization, leakage checks
│   ├── models.py                    # ANN, 1D-CNN, LSTM, GRU, CNN-GRU, Hybrid (Keras)
│   ├── training.py                  # seeding, early-stopping fit, fixed-epoch fit
│   ├── evaluation.py                # accuracy, macro-F1, confusion matrix, per-class recall
│   └── plots.py                     # every figure
├── scripts/                         # the pipeline, one script per notebook section
│   ├── 01_prepare_data.py           # Milestone 1: data, checks, splits, EDA figures
│   ├── 02_round1_validation.py      # Round 1: 5-person validation, learning curves, one test
│   ├── 03_round2_cv.py              # Round 2: 4-fold person-wise CV, final retrain, one test
│   ├── 04_experiments.py            # Experiment 1 (sensors) and Experiment 2 (window length)
│   ├── 05_export_results.py         # architecture diagrams + results.json
│   └── run_all.py                   # runs steps 1-5
├── data/
│   ├── README.md
│   ├── raw/                         # UCI download (git-ignored, created automatically)
│   └── processed/har_clean_splits.npz   # normalized, person-split windows (Round 1 split)
├── outputs/                         # results from our Colab run (T4 GPU)
│   ├── results.json                 # every reported number
│   ├── results_*.csv                # per-seed, per-fold and summary tables
│   └── figures/                     # EDA, learning curves, confusion matrices, comparisons, architectures
└── docs/
    └── Team3_HAR_Presentation.pptx  # 15-minute class presentation
```

## Setup

Python 3.10–3.12.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Architecture diagrams also need Graphviz (`brew install graphviz` or `apt install graphviz`). Without it, step 5 still writes text summaries and skips only the PNG diagrams.

## Run

```bash
python scripts/run_all.py            # full pipeline: download data, train, evaluate, export
python scripts/run_all.py 3 4 5      # only some steps (later steps need earlier outputs)
```

* **Data download:** step 1 downloads the UCI HAR dataset (~60 MB) into `data/raw/` on first run.
* **Runtime:** about 1–1.5 h on a Colab T4 GPU (LSTM/GRU dominate), and several hours on CPU.
* **Where results go:** results overwrite `outputs/`. Trained models (seed 42) go to `outputs/models/`.

**Google Colab:**
```python
!git clone https://github.com/csci5122-team3/har-smartphone-deep-learning.git
%cd har-smartphone-deep-learning
!pip install -q -r requirements.txt
!python scripts/run_all.py
```

**Smoke test:** `HAR_QUICK=1 python scripts/run_all.py` runs 1 seed and at most 2 epochs to check the code end to end. Its numbers are meaningless; don't report them.

## Method

1. **Data.** UCI HAR has 30 volunteers, a Samsung Galaxy S II on the waist and 50 Hz sampling. Signals are cut into 2.56 s windows (128 × 9 channels) with 50% overlap, and the dataset also provides 561 engineered features per window.
2. **No leakage.**
   * Splits are always by person: 21 train and 9 test (the official split).
   * Round 1 validation holds out 5 of the training people.
   * Normalization uses training statistics only. In CV it is recomputed inside each fold.
   * We checked that no person and no identical window is shared between splits.
3. **Training.**
   * Adam (lr 1e-3), batch size 64, sparse categorical cross-entropy.
   * Dropout 0.3–0.4 and L2 1e-4.
   * Early stopping on validation loss (patience 8, best weights restored), plus ReduceLROnPlateau.
   * Seeds 42, 7 and 123.
4. **Round 1.** A 5-person validation set suggested 96–99% accuracy, but the test gave 90–93%, and GRU fell from 1st to 3rd.
5. **Round 2.** We used 4-fold GroupKFold over the 21 training people.
   * The model with the best CV macro-F1 was selected.
   * Every model was retrained on all 21 people for max(5, median best CV epoch) epochs, then evaluated on the 9 test people.
   * **How the test people were used:** they were never used to train, tune or select a model, and were evaluated twice, at the end of Round 1 and at the end of Round 2. The Round 1 result is what showed the 5-person validation set was unreliable, and the two blended designs (CNN-GRU and Hybrid) were added in Round 2 after we had seen it, so the Round 2 test numbers are not completely blind; we report both rounds for that reason.
6. **Experiments.** These are analysis only and do not affect model selection.
   * **Sensors:** accelerometer only, gyroscope only, or both.
   * **Window length:** 0.64, 1.28, 1.92 or 2.56 s.

## Reproducibility notes

* The scripts reproduce the notebook's exact splits (Round 1 validation people 1, 3, 15, 25, 27, and the same 4 CV folds) and identical architectures (parameter counts match).
* GPU training is not bit-for-bit deterministic, so expect small differences (≈ ±0.5 points) between runs.
* Tested with TensorFlow 2.21.0, numpy 2.x, pandas 2.2–3.0, scikit-learn 1.5+, matplotlib 3.8+ and seaborn 0.13.

## Data and citation

D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), licensed CC BY 4.0.
