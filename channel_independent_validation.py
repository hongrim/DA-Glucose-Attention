"""Channel-independent (group-held-out) evaluation for DA/Glucose EIS.

Compare only: PLSR, SVR_RBF, NoAttention, Attention.
CRITICAL: a channel ID must identify a physically independent electrode for the
result to count as electrode-independent validation. If channels share a device
or measurement batch, replace channel groups with the corresponding device/batch IDs.

Changes versus original sample-random protocol:
- Train / validation / test contain disjoint channel IDs.
- Both scalers are fitted exclusively to training samples.
- No attention-dependent channel filtering.
- Validation is used for early stopping; results reported on held-out test only.
- Both neural networks use identical training procedures.
"""
import os
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import random
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout, Reshape, GlobalAveragePooling1D, Layer, LayerNormalization, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ======================= USER SETTINGS =======================
DOP_FILE = r'D:\실험\impedance\20250710\zl\dopa02341.xlsx'
GLU_FILE = r'D:\실험\impedance\20250710\zl\glu02341.xlsx'
OUTPUT_DIR = Path(r'C:\Users\hongr\Untitled Folder 4\channel_independent_results')
SPLIT_SEED = 42
TEST_CHANNEL_FRACTION = 0.20  # percent of channel IDs, NOT samples
VAL_CHANNEL_FRACTION_OF_REMAINING = 0.20
TRAINING_SEEDS = [65]         # change to [65,66,67,68,69] for repetition
PRETRAIN_EPOCHS = 500        # original two-stage recipe, but NO channel filter
FINETUNE_EPOCHS = 500
BATCH_SIZE = 16
# =============================================================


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


def build_model(n_features, attention):
    inp = Input(shape=(n_features,))
    x = Dense(256, activation='relu')(inp)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Reshape((16, 8))(x)

    def branch(label):
        if attention:
            h = SimpleAttention(64, name=f'{label}_attention')(x)
        else:
            # Same no-attention branch as previous comparison (local projection,
            # residual, layer normalization, no QK interaction).
            v = Dense(64, name=f'{label}_v')(x)
            residual = Dense(64, name=f'{label}_res')(x)
            h = LayerNormalization()(Add()([Dropout(0.1)(v), residual]))
        return Dense(1, name=label)(GlobalAveragePooling1D()(h))

    model = Model(inp, [branch('dopamine'), branch('glucose')], name='Attention' if attention else 'NoAttention')
    compile_model(model)
    return model


def compile_model(model):
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss={'dopamine': Huber(), 'glucose': Huber()})


def fit_model(model, xtr, ytr, xval, yval):
    targets = lambda y: {'dopamine': y[:, 0], 'glucose': y[:, 1]}
    val = (xval, targets(yval))
    if PRETRAIN_EPOCHS:
        model.fit(xtr, targets(ytr), validation_data=val,
                  epochs=PRETRAIN_EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    # Same original two-stage schedule, but stage 2 has no model-dependent filter.
    compile_model(model)
    cb = [EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
          ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5)]
    model.fit(xtr, targets(ytr), validation_data=val,
              epochs=FINETUNE_EPOCHS, batch_size=BATCH_SIZE, callbacks=cb, verbose=0)


def report(model, seed, y_true, y_pred, n_params=np.nan):
    return dict(Model=model, Seed=seed, Parameters=n_params,
                DA_R2=r2_score(y_true[:, 0], y_pred[:, 0]),
                DA_RMSE=np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0])),
                Glu_R2=r2_score(y_true[:, 1], y_pred[:, 1]),
                Glu_RMSE=np.sqrt(mean_squared_error(y_true[:, 1], y_pred[:, 1])))


def export_fig(summary):
    plt.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False})
    order = ['PLSR', 'SVR_RBF', 'NoAttention', 'Attention']
    data = summary.set_index('Model').loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=160)
    for ax, analyte, unit in zip(axes, ['DA', 'Glu'], ['nM', 'mg/dL']):
        vals = data[f'{analyte}_RMSE_mean'].to_numpy()
        err = data[f'{analyte}_RMSE_sd'].fillna(0).to_numpy()
        ax.bar(np.arange(4), vals, yerr=err, capsize=3, width=0.68,
               color=['#B8C4D0', '#849AAD', '#536F8B', '#157A7C'])
        ax.set_xticks(range(4), ['PLSR', 'SVR', 'No Att.', 'Attention'])
        ax.set_ylabel(f'RMSE ({unit})')
        ax.set_title('Dopamine' if analyte == 'DA' else 'Glucose')
        ax.set_ylim(0, max(vals + err) * 1.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'channel_independent_RMSE.svg', bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'channel_independent_RMSE.png', dpi=600, bbox_inches='tight')
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, Y, channels, da_labels, glu_labels = prepare_dataset()
    tr, va, te = split_groups(X, Y, channels)
    sx, sy = StandardScaler(), StandardScaler()
    Xtr, Xva, Xte = sx.fit_transform(X[tr]), sx.transform(X[va]), sx.transform(X[te])
    Ytr, Yva, Yte = sy.fit_transform(Y[tr]), sy.transform(Y[va]), sy.transform(Y[te])
    joblib.dump(sx, OUTPUT_DIR / 'scaler_X_train_only.joblib')
    joblib.dump(sy, OUTPUT_DIR / 'scaler_Y_train_only.joblib')
    partition = np.full(len(Y), 'unassigned', dtype=object)
    partition[tr], partition[va], partition[te] = 'train', 'validation', 'test'
    pd.DataFrame({'sample_index': np.arange(len(Y)), 'channel': channels,
                  'DA_concentration': da_labels, 'Glu_concentration': glu_labels,
                  'partition': partition}).to_csv(OUTPUT_DIR / 'split_manifest.csv', index=False)
    print(f'Samples: {len(Y)}, Channels: {len(np.unique(channels))}, Features: {X.shape[1]}')
    for name, idx in [('train', tr), ('validation', va), ('test', te)]:
        print(f'{name}: {len(idx)} samples, {len(np.unique(channels[idx]))} independent channel IDs: {sorted(np.unique(channels[idx]).tolist())}')
    results, predictions = [], []
    ytrue = Y[te]
    classics = {
        'PLSR': PLSRegression(n_components=2),
        'SVR_RBF': MultiOutputRegressor(SVR(kernel='rbf', C=10.0, epsilon=0.1)),
    }
    for name, model in classics.items():
        model.fit(Xtr, Ytr)
        pred = sy.inverse_transform(np.asarray(model.predict(Xte)).reshape(-1, 2))
        results.append(report(name, None, ytrue, pred))
        predictions.append(pd.DataFrame({'Model': name, 'Seed': np.nan, 'channel': channels[te],
                                         'DA_true': ytrue[:, 0], 'DA_pred': pred[:, 0],
                                         'Glu_true': ytrue[:, 1], 'Glu_pred': pred[:, 1]}))
        print(f'{name}: DA RMSE {results[-1]["DA_RMSE"]:.4f}, Glu RMSE {results[-1]["Glu_RMSE"]:.4f}')
    for variant in ['NoAttention', 'Attention']:
        for seed in TRAINING_SEEDS:
            tf.keras.backend.clear_session()
            reset_seed(seed)
            model = build_model(X.shape[1], attention=(variant == 'Attention'))
            fit_model(model, Xtr, Ytr, Xva, Yva)
            pred_scaled = np.column_stack([p.reshape(-1) for p in model.predict(Xte, verbose=0)])
            pred = sy.inverse_transform(pred_scaled)
            results.append(report(variant, seed, ytrue, pred, model.count_params()))
            predictions.append(pd.DataFrame({'Model': variant, 'Seed': seed, 'channel': channels[te],
                                             'DA_true': ytrue[:, 0], 'DA_pred': pred[:, 0],
                                             'Glu_true': ytrue[:, 1], 'Glu_pred': pred[:, 1]}))
            print(f'{variant} seed {seed}: DA RMSE {results[-1]["DA_RMSE"]:.4f}, Glu RMSE {results[-1]["Glu_RMSE"]:.4f}')
    df = pd.DataFrame(results)
    summary = df.groupby('Model', sort=False).agg(
        Runs=('DA_RMSE', 'size'), Parameters=('Parameters', 'mean'),
        DA_R2_mean=('DA_R2', 'mean'), DA_R2_sd=('DA_R2', 'std'),
        DA_RMSE_mean=('DA_RMSE', 'mean'), DA_RMSE_sd=('DA_RMSE', 'std'),
        Glu_R2_mean=('Glu_R2', 'mean'), Glu_R2_sd=('Glu_R2', 'std'),
        Glu_RMSE_mean=('Glu_RMSE', 'mean'), Glu_RMSE_sd=('Glu_RMSE', 'std')).reset_index()
    with pd.ExcelWriter(OUTPUT_DIR / 'channel_independent_results.xlsx') as writer:
        df.to_excel(writer, sheet_name='Individual_runs', index=False)
        summary.to_excel(writer, sheet_name='Summary', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT_DIR / 'test_predictions.csv', index=False)
    export_fig(summary)
    print('\n', summary.to_string(index=False))
    print('\nAll outputs:', OUTPUT_DIR.resolve())
    print('NOTE: these are group-held-out TEST metrics, unlike original random-split validation metrics.')
    print('NOTE: channel independence only implies electrode independence if channel IDs identify independent electrodes.')
    print('NOTE: Cartesian-combined analyte spectra are not true simultaneous dual-analyte mixture measurements.')


if __name__ == '__main__':
    main()
