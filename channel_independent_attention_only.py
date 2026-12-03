"""Independent-channel validation of the original Dual-Attention DA/Glucose model.
Only ONE model is trained. A channel appears in exactly one of train/val/test.
Run on your Windows machine with the original Excel files.
"""
import os
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
import random
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout, Reshape, GlobalAveragePooling1D, Layer, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ========== EDIT THESE PATHS ==========
DOP_FILE = r"D:\실험\impedance\20250710\zl\dopa02341.xlsx"
GLU_FILE = r"D:\실험\impedance\20250710\zl\glu02341.xlsx"
OUTPUT_DIR = Path(r"C:\Users\hongr\Untitled Folder 4\channel_only_attention_results")
# =====================================
SPLIT_SEED = 42
TEST_CHANNEL_FRACTION = 0.20
VAL_CHANNEL_FRACTION_OF_REMAINING = 0.20
TRAINING_SEEDS = [65]  # optionally [65,66,67,68,69] for mean +/- SD
PRETRAIN_EPOCHS = 500
FINETUNE_EPOCHS = 500
BATCH_SIZE = 16

def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_sheets(path):
    z = pd.read_excel(path, sheet_name='Z')
    ph = pd.read_excel(path, sheet_name='phase')
    for df in [z, ph]:
        df.columns = [str(c).strip().lower() for c in df.columns]
    if 'frequency' not in z or 'frequency' not in ph:
        raise ValueError(f'Missing frequency column in {path}')
    # Align phase to impedance frequencies rather than applying Z mask to phase.
    z = z.loc[z.frequency.between(1, 1000)].reset_index(drop=True)
    ph = ph.loc[ph.frequency.between(1, 1000)].reset_index(drop=True)
    if not np.allclose(z.frequency.to_numpy(float), ph.frequency.to_numpy(float), rtol=1e-6, atol=1e-6):
        raise ValueError(f'Z/phase frequency rows do not align in {path}')
    return z, ph


def subtract_zero(df):
    result = df.copy()
    refs = {}
    for col in df.columns:
        if col == 'frequency':
            continue
        try:
            conc, ch = col.split('-')
            if float(conc) == 0:
                refs[ch] = df[col].to_numpy(dtype=float)
        except (ValueError, TypeError):
            continue
    for col in df.columns:
        if col == 'frequency':
            continue
        try:
            _, ch = col.split('-')
            if ch in refs:
                result[col] = df[col].to_numpy(dtype=float) - refs[ch]
        except (ValueError, TypeError):
            continue
    return result


def extract(z, phase):
    result = {}
    for col in z.columns:
        if col == 'frequency' or col not in phase:
            continue
        try:
            conc, ch = col.split('-')
            conc = float(conc)
        except (ValueError, TypeError):
            continue
        result.setdefault(ch, {})[conc] = np.r_[z[col].to_numpy(float), phase[col].to_numpy(float)]
    return result


def prepare_dataset():
    dz, dp = load_sheets(DOP_FILE)
    gz, gp = load_sheets(GLU_FILE)
    da = extract(subtract_zero(dz), subtract_zero(dp))
    glu = extract(subtract_zero(gz), subtract_zero(gp))
    shared = sorted(set(da).intersection(glu), key=lambda s: int(s))
    X, Y, channels, da_labels, glu_labels = [], [], [], [], []
    for ch in shared:
        for dc in da[ch]:
            for gc in glu[ch]:
                X.append(np.r_[da[ch][dc], glu[ch][gc]])
                Y.append([dc, gc])
                channels.append(int(ch))
                da_labels.append(dc)
                glu_labels.append(gc)
    X, Y, channels = np.asarray(X, dtype=float), np.asarray(Y, dtype=float), np.asarray(channels, dtype=int)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('NaNs or infinite values detected in inputs/targets')
    # Preserve original role and group-ID encoding, with fixed column count.
    role = (channels - 1) % 8
    grp = (channels - 1) // 8
    role_ohe = np.eye(8)[role]
    grp_ohe = np.eye(int(grp.max()) + 1)[grp]
    X_aug = np.column_stack([X, role_ohe, grp_ohe])
    return X_aug, Y, channels, da_labels, glu_labels


def split_groups(X, Y, channels):
    all_idx = np.arange(len(Y))
    outer = GroupShuffleSplit(n_splits=1, test_size=TEST_CHANNEL_FRACTION, random_state=SPLIT_SEED)
    dev_idx, test_idx = next(outer.split(X, Y, groups=channels))
    inner = GroupShuffleSplit(n_splits=1, test_size=VAL_CHANNEL_FRACTION_OF_REMAINING, random_state=SPLIT_SEED + 1)
    tr_local, val_local = next(inner.split(X[dev_idx], Y[dev_idx], groups=channels[dev_idx]))
    train_idx, val_idx = dev_idx[tr_local], dev_idx[val_local]
    channel_sets = [set(channels[idx]) for idx in (train_idx, val_idx, test_idx)]
    assert not (channel_sets[0] & channel_sets[1] or channel_sets[0] & channel_sets[2] or channel_sets[1] & channel_sets[2])
    assert len(set(np.r_[train_idx, val_idx, test_idx])) == len(all_idx)
    return train_idx, val_idx, test_idx


class SimpleAttention(Layer):
    def __init__(self, units, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.units, self.dropout_rate = units, dropout_rate
        self.q_dense, self.k_dense, self.v_dense = Dense(units), Dense(units), Dense(units)
        self.res_dense, self.dropout, self.norm = Dense(units), Dropout(dropout_rate), LayerNormalization()

    def call(self, inputs, training=None):
        q, k, v = self.q_dense(inputs), self.k_dense(inputs), self.v_dense(inputs)
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.units, tf.float32))
        weights = tf.nn.softmax(scores, axis=-1)
        out = self.dropout(tf.matmul(weights, v), training=training)
        return self.norm(out + self.res_dense(inputs))

    def get_config(self):
        return {**super().get_config(), 'units': self.units, 'dropout_rate': self.dropout_rate}



def build_attention_model(n_features):
    inputs = Input(shape=(n_features,))
    x = Dense(256, activation="relu")(inputs)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    x = Reshape((16, 8))(x)
    da = SimpleAttention(64, name="da_attention")(x)
    glu = SimpleAttention(64, name="glu_attention")(x)
    da_out = Dense(1, name="dopamine")(GlobalAveragePooling1D()(da))
    glu_out = Dense(1, name="glucose")(GlobalAveragePooling1D()(glu))
    model = Model(inputs, [da_out, glu_out], name="Dual_Attention")
    compile_model(model)
    return model


def compile_model(model):
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss={"dopamine": Huber(), "glucose": Huber()})


def make_targets(y):
    return {"dopamine": y[:, 0], "glucose": y[:, 1]}


def fit_original_architecture(model, Xtrain, Ytrain, Xval, Yval):
    # Original two-stage training structure, EXCEPT omit model-based channel
    # outlier filtering: filtering by attention prediction error could bias
    # claims about generalization to entirely unseen electrodes.
    validation = (Xval, make_targets(Yval))
    if PRETRAIN_EPOCHS:
        model.fit(Xtrain, make_targets(Ytrain), validation_data=validation,
                  epochs=PRETRAIN_EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    compile_model(model)  # reinitialize optimizer, preserve network weights
    callbacks = [EarlyStopping(monitor="val_loss", patience=30,
                               restore_best_weights=True),
                 ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)]
    history = model.fit(Xtrain, make_targets(Ytrain), validation_data=validation,
                        epochs=FINETUNE_EPOCHS, batch_size=BATCH_SIZE,
                        callbacks=callbacks, verbose=0)
    return history


def scores(ytrue, ypred):
    return {
        "DA_R2": r2_score(ytrue[:, 0], ypred[:, 0]),
        "DA_RMSE_nM": np.sqrt(mean_squared_error(ytrue[:, 0], ypred[:, 0])),
        "Glu_R2": r2_score(ytrue[:, 1], ypred[:, 1]),
        "Glu_RMSE_mg_dL": np.sqrt(mean_squared_error(ytrue[:, 1], ypred[:, 1]))
    }


def make_scatter(ytrue, ypred, seed):
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=120)
    for j, (ax, label, units) in enumerate(zip(
            axes, ["Dopamine", "Glucose"], ["nM", "mg/dL"])):
        ax.scatter(ytrue[:, j], ypred[:, j], s=21, alpha=0.7, edgecolor="none")
        lo = min(ytrue[:, j].min(), ypred[:, j].min())
        hi = max(ytrue[:, j].max(), ypred[:, j].max())
        span = max(hi-lo, 1e-6)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="0.35", linewidth=1)
        ax.set_xlim(lo-0.05*span, hi+0.05*span)
        ax.set_ylim(lo-0.05*span, hi+0.05*span)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(label)
        ax.set_xlabel(f"Actual concentration ({units})")
        ax.set_ylabel(f"Predicted concentration ({units})")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"heldout_predicted_vs_actual_seed{seed}.svg", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"heldout_predicted_vs_actual_seed{seed}.png",
                dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, Y, channels, da_conc, glu_conc = prepare_dataset()
    train_idx, val_idx, test_idx = split_groups(X, Y, channels)

    sets = {"train": set(channels[train_idx]),
            "validation": set(channels[val_idx]),
            "test": set(channels[test_idx])}
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])

    # Fit scalers AFTER the channel split, using TRAIN data only.
    sx, sy = StandardScaler(), StandardScaler()
    xtr, xval, xte = sx.fit_transform(X[train_idx]), sx.transform(X[val_idx]), sx.transform(X[test_idx])
    ytr, yval = sy.fit_transform(Y[train_idx]), sy.transform(Y[val_idx])
    joblib.dump(sx, OUTPUT_DIR / "scaler_X_train_only.joblib")
    joblib.dump(sy, OUTPUT_DIR / "scaler_Y_train_only.joblib")

    split_labels = np.full(len(Y), "", dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "validation"
    split_labels[test_idx] = "test"
    manifest = pd.DataFrame({"sample_index": np.arange(len(Y)),
        "channel": channels, "DA_conc_nM": da_conc,
        "Glu_conc_mg_dL": glu_conc, "partition": split_labels})
    manifest.to_csv(OUTPUT_DIR / "split_manifest.csv", index=False)
    pd.DataFrame([{"partition": name, "channel": ch} for name, chs in sets.items()
                  for ch in sorted(chs)]).to_csv(OUTPUT_DIR / "channel_assignments.csv", index=False)

    print(f"Samples: {len(Y)} | Channels: {len(np.unique(channels))} | Features: {X.shape[1]}")
    for part, ix in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        print(f"{part}: {len(ix)} samples, {len(set(channels[ix]))} channels")
    print("Verified: no channel IDs overlap across partitions.")

    results, predictions = [], []
    for seed in TRAINING_SEEDS:
        tf.keras.backend.clear_session()
        reset_seed(seed)
        model = build_attention_model(X.shape[1])
        fit_original_architecture(model, xtr, ytr, xval, yval)
        pred_parts = model.predict(xte, verbose=0)
        pred_scaled = np.column_stack([p.reshape(-1) for p in pred_parts])
        pred = sy.inverse_transform(pred_scaled)
        row = {"Model": "Attention", "Seed": seed,
               "Parameters": model.count_params(), **scores(Y[test_idx], pred)}
        results.append(row)
        predictions.append(pd.DataFrame({"seed": seed, "channel": channels[test_idx],
            "DA_actual_nM": Y[test_idx, 0], "DA_predicted_nM": pred[:, 0],
            "Glu_actual_mg_dL": Y[test_idx, 1],
            "Glu_predicted_mg_dL": pred[:, 1]}))
        make_scatter(Y[test_idx], pred, seed)
        model.save(OUTPUT_DIR / f"attention_seed{seed}.keras")
        print(f"Attention {seed} TEST: DA R2={row['DA_R2']:.4f}, "
              f"RMSE={row['DA_RMSE_nM']:.4f} nM; "
              f"Glucose R2={row['Glu_R2']:.4f}, "
              f"RMSE={row['Glu_RMSE_mg_dL']:.4f} mg/dL")

    runs = pd.DataFrame(results)
    summary = runs[["DA_R2", "DA_RMSE_nM", "Glu_R2", "Glu_RMSE_mg_dL"]].agg(["mean", "std"]).T
    with pd.ExcelWriter(OUTPUT_DIR / "channel_independent_attention.xlsx") as writer:
        runs.to_excel(writer, sheet_name="Independent_test", index=False)
        summary.to_excel(writer, sheet_name="Summary")
        manifest.to_excel(writer, sheet_name="Split_manifest", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "heldout_test_predictions.csv", index=False)
    print("Saved files to:", OUTPUT_DIR)
    print("IMPORTANT: only interpret channel-held-out as electrode-independent if channel IDs map to physically independent electrodes.")
    print("IMPORTANT: Cartesian-combined DA/Glu spectra do not establish real simultaneous-matrix performance.")

if __name__ == "__main__":
    main()
