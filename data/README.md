# Data

## `raw/` (not in git)
`scripts/01_prepare_data.py` downloads the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (~60 MB zip) here on first run and caches the parsed arrays as `uci_har_arrays.npz` so later steps load in seconds. The data comes from 30 volunteers wearing a Samsung Galaxy S II on the waist and is sampled at 50 Hz. Signals are cut into 2.56 s windows (128 time steps) with 50% overlap, and the dataset provides 561 engineered features per window. The official split is 21 training people (7,352 windows) and 9 test people (2,947 windows).

## `processed/har_clean_splits.npz`
These are the cleaned, normalized windows used in Round 1. The split is by person, so no person appears in two splits. Normalization is per channel and uses training statistics only.

| key | shape | meaning |
|---|---|---|
| `X_train`, `y_train`, `subj_train` | (5551, 128, 9), (5551,), (5551,) | 16 training people |
| `X_val`, `y_val`, `subj_val` | (1801, 128, 9), … | 5 validation people (1, 3, 15, 25, 27) |
| `X_test`, `y_test`, `subj_test` | (2947, 128, 9), … | 9 unseen test people |
| `mean`, `std` | (9,) | training-set channel statistics (`X_raw = X * std + mean`) |
| `signals` | (9,) | channel names (body_acc xyz, body_gyro xyz, total_acc xyz) |
| `labels` | (6,) | activity names; `y` is 0–5 in this order |

```python
import numpy as np
d = np.load("data/processed/har_clean_splits.npz")
X_train, y_train = d["X_train"], d["y_train"]
```

Source: Anguita et al., ESANN 2013, licensed CC BY 4.0.
