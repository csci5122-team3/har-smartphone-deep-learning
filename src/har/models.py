"""Keras architectures: two ANNs, 1D-CNN, LSTM, GRU and two blended designs (CNN-GRU, Hybrid)."""
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from . import config


def _l2():
    return regularizers.l2(config.L2_WEIGHT)


def _conv_block(x, filters_kernels, pool=False):
    for f, k in filters_kernels:
        x = layers.Conv1D(f, k, padding="same", activation="relu", kernel_regularizer=_l2())(x)
    if pool:
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.3)(x)
    return x


def _cnn_trunk(x):
    """Conv1D 64,64 (k=5) -> max-pool -> Conv1D 128,128 (k=3) -> global average pool."""
    x = _conv_block(x, [(64, 5), (64, 5)], pool=True)
    x = _conv_block(x, [(128, 3), (128, 3)])
    x = layers.GlobalAveragePooling1D()(x)
    return layers.Dropout(0.4)(x)


def uses_features(kind):
    return kind.startswith("ANN (561")


def model_inputs(kind, X, F):
    """Select what a model consumes: engineered features, raw windows, or both (Hybrid)."""
    if uses_features(kind):
        return F
    if kind.startswith("Hybrid"):
        return [X, F]
    return X


def build_model(kind, timesteps=128, channels=9, n_features=561):
    """Build and compile one of config.CANDIDATES."""
    if kind == "CNN-GRU (blended)":
        inp = keras.Input((timesteps, channels))
        x = _conv_block(inp, [(64, 5), (64, 5)], pool=True)
        x = layers.GRU(64)(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu", kernel_regularizer=_l2())(x)
        model = keras.Model(inp, layers.Dense(config.N_CLASSES, activation="softmax")(x), name="CNN_GRU")

    elif kind.startswith("Hybrid"):
        raw = keras.Input((timesteps, channels), name="raw_signals")
        feats = keras.Input((n_features,), name="engineered_features")
        a = _cnn_trunk(raw)
        b = layers.Dense(128, activation="relu", kernel_regularizer=_l2())(feats)
        b = layers.Dropout(0.4)(b)
        z = layers.Concatenate()([a, b])
        z = layers.Dense(64, activation="relu", kernel_regularizer=_l2())(z)
        z = layers.Dropout(0.3)(z)
        model = keras.Model([raw, feats], layers.Dense(config.N_CLASSES, activation="softmax")(z), name="Hybrid")

    else:
        inp = keras.Input((n_features,)) if uses_features(kind) else keras.Input((timesteps, channels))
        x = inp
        if kind.startswith("ANN"):
            if kind == "ANN (raw signals)":
                x = layers.Flatten()(x)
            for units in (256, 128):
                x = layers.Dense(units, activation="relu", kernel_regularizer=_l2())(x)
                x = layers.Dropout(0.4)(x)
        elif kind == "1D-CNN":
            x = _cnn_trunk(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=_l2())(x)
        elif kind in ("LSTM", "GRU"):
            rnn = layers.LSTM if kind == "LSTM" else layers.GRU
            x = rnn(64, return_sequences=True)(x)
            x = layers.Dropout(0.3)(x)
            x = rnn(64)(x)
            x = layers.Dropout(0.3)(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=_l2())(x)
        else:
            raise ValueError(f"Unknown model kind: {kind}")
        out = layers.Dense(config.N_CLASSES, activation="softmax")(x)
        model = keras.Model(inp, out, name=kind.replace(" ", "_").replace("(", "").replace(")", ""))

    model.compile(optimizer=keras.optimizers.Adam(config.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
