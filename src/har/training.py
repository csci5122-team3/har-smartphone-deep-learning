"""Training helpers: seeding, early-stopping fits (validation) and fixed-epoch fits (final retrain)."""
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import config
from .evaluation import scores
from .models import build_model, uses_features

tf.get_logger().setLevel("ERROR")      # hide tf.function retracing warnings from repeated predict() calls


def set_seed(seed):
    keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _input_shapes(kind, X):
    if uses_features(kind):
        return {"n_features": X.shape[1]}
    if isinstance(X, (list, tuple)):              # Hybrid: [raw windows, engineered features]
        return {"timesteps": X[0].shape[1], "channels": X[0].shape[2], "n_features": X[1].shape[1]}
    return {"timesteps": X.shape[1], "channels": X.shape[2]}


def _callbacks():
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.EARLY_STOP_PATIENCE, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=config.LR_FACTOR,
                                              patience=config.LR_PATIENCE, min_lr=config.MIN_LR)]


def predict_classes(model, X):
    return model.predict(X, verbose=0).argmax(1)


def fit_early_stopping(kind, X_tr, y_tr, X_va, y_va, seed=config.SEED, verbose=0):
    """Train with early stopping on validation loss (best weights restored). Returns model, history, metrics."""
    set_seed(seed)
    model = build_model(kind, **_input_shapes(kind, X_tr))
    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=config.MAX_EPOCHS,
                  batch_size=config.BATCH_SIZE, callbacks=_callbacks(), verbose=verbose)
    s = scores(y_va, predict_classes(model, X_va))
    best = int(np.argmin(h.history["val_loss"]))
    metrics = {"model": kind, "seed": seed, "params": model.count_params(), "epochs_run": len(h.history["loss"]),
               "best_epoch": best + 1, "train_acc@best": h.history["accuracy"][best],
               "val_acc": s["acc"], "val_macroF1": s["macro_f1"], "sec": round(time.time() - t0, 1)}
    return model, h.history, metrics


def fit_fixed_epochs(kind, X, y, epochs, seed=config.SEED, verbose=0):
    """Retrain on all training people for a fixed number of epochs (chosen by cross-validation)."""
    set_seed(seed)
    model = build_model(kind, **_input_shapes(kind, X))
    model.fit(X, y, epochs=epochs, batch_size=config.BATCH_SIZE, verbose=verbose)
    return model


def final_epochs(median_best_epoch):
    return max(config.MIN_FINAL_EPOCHS, int(median_best_epoch))
