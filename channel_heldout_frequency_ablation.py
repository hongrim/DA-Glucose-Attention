# -*- coding: utf-8 -*-
"""Frequency ablation on the ORIGINAL channel-held-out test partition.

Requires channel_independent_attention_only.py (the training script) next to
this file, and its ORIGINAL Excel files + saved model/scalers/manifest.
Does NOT retrain and does NOT make a new split.

Install: pip install numpy pandas scipy scikit-learn tensorflow joblib openpyxl matplotlib
"""
import importlib.util
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from tensorflow.keras.models import load_model

# ======================== CONFIGURATION =========================
TRAIN_SCRIPT = Path(__file__).with_name('channel_independent_attention_only.py')
# Folder produced by your earlier CHANNEL-HELD-OUT training run:
TRAIN_OUTPUT_DIR = Path(r'C:\Users\hongr\Untitled Folder 4\channel_only_attention_results')
MODEL_SEED = 65
OUT_DIR = TRAIN_OUTPUT_DIR / 'frequency_ablation_heldout'

# Use exactly the same 1–1000 Hz input features as in training.
BANDS_HZ = [(1, 3), (3, 10), (10, 30), (30, 100), (100, 300), (300, 1000)]
RUN_SINGLE_FREQUENCY = True
RANDOM_CONTROL_REPEATS = 100
RANDOM_SEED = 2026
# A separate comparison of single-frequency changes may be noisy; no significance
# claim is made merely because a band is above the random masking mean.
# =================================================================


def import_original_training_script(script_file):
    if not script_file.is_file():
        raise FileNotFoundError(f'Missing training script: {script_file}')
    spec = importlib.util.spec_from_file_location('heldout_training_source', script_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_original_partition(mod, X, Y, channels, i_train, i_val, i_test):
    """Verify saved partition rather than silently treating a new split as old."""
    manifest_path = TRAIN_OUTPUT_DIR / 'split_manifest.csv'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'Missing {manifest_path}. Restore the original split_manifest.csv '
            'from your training run; do NOT silently recreate a supposedly identical test set.')
    m = pd.read_csv(manifest_path)
    required = {'sample_index', 'channel', 'DA_conc_nM', 'Glu_conc_mg_dL', 'partition'}
    if not required.issubset(m):
        raise ValueError(f'Split manifest missing columns: {required - set(m)}')
    if len(m) != len(Y) or not np.array_equal(m.sample_index.to_numpy(int), np.arange(len(Y))):
        raise ValueError('Dataset row count/order differs from original manifest.')
    if not np.array_equal(m.channel.to_numpy(int), channels):
        raise ValueError('Channel order differs from saved training manifest.')
    if not np.allclose(m.DA_conc_nM.to_numpy(float), Y[:, 0]) or not np.allclose(m.Glu_conc_mg_dL.to_numpy(float), Y[:, 1]):
        raise ValueError('Target concentrations differ from original training manifest.')
    expected = np.full(len(Y), '', dtype=object)
    expected[i_train], expected[i_val], expected[i_test] = 'train', 'validation', 'test'
    if not np.array_equal(m.partition.astype(str).to_numpy(), expected):
        raise ValueError('Current split does not match the SAVED split_manifest.csv!')
    tr, val, te = (set(channels[i]) for i in (i_train, i_val, i_test))
    if tr & te or val & te or tr & val:
        raise ValueError('Channel leakage: train/val/test channel IDs overlap.')
    return m


def frequency_from_original_excels(mod):
    dz, dp = mod.load_sheets(mod.DOP_FILE)
    gz, gp = mod.load_sheets(mod.GLU_FILE)
    freqs = [d.frequency.to_numpy(float) for d in (dz, dp, gz, gp)]
    ref = freqs[0]
    if not all(len(v) == len(ref) and np.allclose(v, ref, rtol=1e-6, atol=1e-8) for v in freqs):
        raise ValueError('DA/Glucose Z/phase frequency grids do not match; cannot map columns safely.')
    if not np.isfinite(ref).all() or len(ref) != len(np.unique(ref)):
        raise ValueError('Invalid/duplicate frequencies.')
    return ref


def scores(y, p):
    return {
        'DA_RMSE_nM': float(np.sqrt(mean_squared_error(y[:, 0], p[:, 0]))),
        'DA_R2': float(r2_score(y[:, 0], p[:, 0])),
        'Glu_RMSE_mg_dL': float(np.sqrt(mean_squared_error(y[:, 1], p[:, 1]))),
        'Glu_R2': float(r2_score(y[:, 1], p[:, 1])),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10})
    mod = import_original_training_script(TRAIN_SCRIPT)
    X, Y, channels, _, _ = mod.prepare_dataset()
    i_train, i_val, i_test = mod.split_groups(X, Y, channels)
    ensure_original_partition(mod, X, Y, channels, i_train, i_val, i_test)

    frequency = frequency_from_original_excels(mod)
    N = len(frequency)
    if X.shape[1] < 4*N:
        raise ValueError(f'Invalid original feature layout: {X.shape[1]} < {4*N}.')
    # Exact training prepare_dataset() order:
    # [DA |Z|(N), DA phase(N), Glucose |Z|(N), Glucose phase(N), role OHE(8), batch OHE]
    # The metadata columns (positions >= 4*N) are intentionally untouched.
    meta_length = X.shape[1] - 4*N
    if meta_length < 8:
        raise ValueError(f'Metadata length {meta_length} unexpectedly < 8; check layout.')

    sx_path = TRAIN_OUTPUT_DIR / 'scaler_X_train_only.joblib'
    sy_path = TRAIN_OUTPUT_DIR / 'scaler_Y_train_only.joblib'
    model_path = TRAIN_OUTPUT_DIR / f'attention_seed{MODEL_SEED}.keras'
    for f in [sx_path, sy_path, model_path]:
        if not f.is_file():
            raise FileNotFoundError(f'Missing original training artifact: {f}')
    sx, sy = joblib.load(sx_path), joblib.load(sy_path)
    if sx.n_features_in_ != X.shape[1]:
        raise ValueError('Model scaler and reconstructed dataset feature dimensions differ.')
    model = load_model(model_path, custom_objects={'SimpleAttention': mod.SimpleAttention}, compile=False)
    if model.input_shape[-1] != X.shape[1]:
        raise ValueError('Model input dimension does not match training dataset.')

    X_test = sx.transform(X[i_test]).astype('float32')
    Y_test = Y[i_test]

    def predict_scaled(x_scaled):
        out = model.predict(x_scaled, batch_size=256, verbose=0)
        if isinstance(out, dict):
            p = np.column_stack([np.asarray(out[k]).reshape(-1) for k in ['dopamine', 'glucose']])
        elif isinstance(out, (list, tuple)):
            if len(out) != 2:
                raise ValueError('Expect exactly two model outputs (DA, Glucose).')
            p = np.column_stack([np.asarray(v).reshape(-1) for v in out])
        else:
            p = np.asarray(out)
        if p.shape != (x_scaled.shape[0], 2):
            raise ValueError(f'Unexpected prediction shape: {p.shape}')
        return sy.inverse_transform(p)

    prediction0 = predict_scaled(X_test)
    baseline = scores(Y_test, prediction0)
    print('Original channel-held-out TEST baseline:', baseline)
    print(f'TEST: {len(i_test)} samples / {len(np.unique(channels[i_test]))} channels; '
          f'{N} frequencies; EIS {4*N} columns; metadata {meta_length} columns')
    print(f'Actual frequency window: {min(frequency):g}–{max(frequency):g} Hz')

    # Optional safety check with the predictions saved during original training.
    old_predictions = TRAIN_OUTPUT_DIR / 'heldout_test_predictions.csv'
    if old_predictions.is_file():
        old = pd.read_csv(old_predictions)
        if 'seed' in old.columns:
            old = old.loc[old.seed == MODEL_SEED]
        if len(old) == len(i_test) and {'DA_predicted_nM', 'Glu_predicted_mg_dL'}.issubset(old):
            ref = old[['DA_predicted_nM', 'Glu_predicted_mg_dL']].to_numpy(float)
            max_abs_diff = np.max(np.abs(prediction0-ref))
            print(f'Max deviation from saved test predictions: {max_abs_diff:.6g}')
            if max_abs_diff > 1e-2:
                raise ValueError('Predictions differ from original saved test predictions. '
                                 'Check model/scalers/input row ordering before ablation.')
        else:
            warnings.warn('Saved prediction CSV cannot be compared (rows/columns differ).')

    conditions = {'DA_only': [0, 1], 'Glucose_only': [2, 3], 'Both': [0, 1, 2, 3]}
    def perturb(freq_idx, condition):
        changed = X_test.copy()
        for block in conditions[condition]:
            changed[:, block*N + np.asarray(freq_idx, dtype=int)] = 0.0
        # Standardized zero represents TRAIN SET feature mean.
        return scores(Y_test, predict_scaled(changed))

    def record(band_name, lo, hi, idx, condition, control, replicate, result):
        row = {'band': band_name, 'f_min_Hz': lo, 'f_max_Hz': hi,
               'n_frequency_points': len(idx), 'condition': condition,
               'control': control, 'replicate': replicate, **result}
        for target, unit in [('DA', 'nM'), ('Glu', 'mg_dL')]:
            row[f'{target}_delta_RMSE_{unit}'] = result[f'{target}_RMSE_{unit}'] - baseline[f'{target}_RMSE_{unit}']
            row[f'{target}_delta_R2'] = result[f'{target}_R2'] - baseline[f'{target}_R2']
        return row

    rng = np.random.default_rng(RANDOM_SEED)
    rows, fine = [], []
    for bi, (lo, hi) in enumerate(BANDS_HZ):
        mask = ((frequency >= lo) & (frequency < hi)) if bi < len(BANDS_HZ)-1 else ((frequency >= lo) & (frequency <= hi))
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            print(f'Skipping {lo}–{hi} Hz: no measured frequencies')
            continue
        band = f'{lo:g}-{hi:g} Hz'
        for condition in conditions:
            result = perturb(idx, condition)
            rows.append(record(band, lo, hi, idx, condition, 'Actual_frequency_band', 0, result))
            for repeat in range(RANDOM_CONTROL_REPEATS):
                # Same number of frequency bins, selected over the full measured range.
                # Matched across |Z| and phase; metadata unchanged.
                random_idx = rng.choice(N, size=len(idx), replace=False)
                result_random = perturb(random_idx, condition)
                rows.append(record(band, lo, hi, random_idx, condition, 'Random_frequencies', repeat+1, result_random))
        print('Finished', band, '(', len(idx), 'points )')

    if RUN_SINGLE_FREQUENCY:
        for k, f in enumerate(frequency):
            for condition in conditions:
                r = perturb(np.array([k]), condition)
                fine.append(record(f'{f:.8g} Hz', float(f), float(f), [k], condition, 'Single_frequency', 0, r))

    df = pd.DataFrame(rows)
    single_df = pd.DataFrame(fine)
    baseline_df = pd.DataFrame([{**baseline, 'n_test_samples': len(i_test),
                                 'n_test_channels': len(np.unique(channels[i_test])),
                                 'frequency_count': N, 'n_EIS_features': 4*N,
                                 'n_metadata_features': meta_length, 'model_seed': MODEL_SEED}])
    actual = df[df.control == 'Actual_frequency_band'].copy()
    random_stats = (df[df.control == 'Random_frequencies']
                    .groupby(['band', 'condition'], sort=False)
                    [['DA_delta_RMSE_nM', 'Glu_delta_RMSE_mg_dL', 'DA_delta_R2', 'Glu_delta_R2']]
                    .agg(['mean', 'std', lambda x: np.quantile(x, .025), lambda x: np.quantile(x, .975)]))
    random_stats.columns = [f'{name}_{stat if isinstance(stat, str) else "quantile"}' for name, stat in random_stats.columns]
    random_stats = random_stats.reset_index()
    random_stats.to_csv(OUT_DIR/'random_control_summary.csv', index=False, encoding='utf-8-sig')
    df.to_csv(OUT_DIR/'band_ablation_all_random_repeats.csv', index=False, encoding='utf-8-sig')
    actual.to_csv(OUT_DIR/'band_ablation_actual.csv', index=False, encoding='utf-8-sig')
    if RUN_SINGLE_FREQUENCY:
        single_df.to_csv(OUT_DIR/'single_frequency_ablation.csv', index=False, encoding='utf-8-sig')
    baseline_df.to_csv(OUT_DIR/'baseline_test_metrics.csv', index=False, encoding='utf-8-sig')

    with pd.ExcelWriter(OUT_DIR/'frequency_ablation_heldout_results.xlsx') as writer:
        baseline_df.to_excel(writer, sheet_name='Baseline', index=False)
        actual.to_excel(writer, sheet_name='Actual_band_ablation', index=False)
        random_stats.to_excel(writer, sheet_name='Random_summary', index=False)
        if RUN_SINGLE_FREQUENCY:
            single_df.to_excel(writer, sheet_name='Single_frequency', index=False)
        pd.DataFrame({'frequency_Hz': frequency}).to_excel(writer, sheet_name='Frequency_grid', index=False)
        pd.DataFrame({'test_sample_index': i_test, 'channel': channels[i_test],
                      'DA_true_nM': Y_test[:, 0], 'Glu_true_mg_dL': Y_test[:, 1],
                      'DA_pred_nM': prediction0[:, 0], 'Glu_pred_mg_dL': prediction0[:, 1]}).to_excel(
                          writer, sheet_name='Test_predictions', index=False)

    for target, col, unit in [('DA', 'DA_delta_RMSE_nM', 'nM'), ('Glu', 'Glu_delta_RMSE_mg_dL', 'mg/dL')]:
        for condition in conditions:
            a = actual[actual.condition == condition]
            rr = random_stats[random_stats.condition == condition]
            if a.empty: continue
            labels = a.band.to_list()
            vals = a[col].to_numpy(float)
            means = np.array([rr.loc[rr.band == b, f'{col}_mean'].iloc[0] for b in labels])
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(x-.18, vals, width=.36, label='Mask the specified band')
            ax.bar(x+.18, means, width=.36, alpha=.65, label='Random-frequency masking (mean)')
            ax.axhline(0, color='0.3', linewidth=.8)
            ax.set_xticks(x, labels, rotation=25, ha='right')
            ax.set_ylabel(f'Change in {target} RMSE ({unit})')
            ax.set_title(f'{target}: {condition} | channel-held-out test')
            ax.legend(fontsize=9)
            fig.tight_layout()
            fig.savefig(OUT_DIR/f'{target}_{condition}_band_ablation.svg')
            fig.savefig(OUT_DIR/f'{target}_{condition}_band_ablation.png', dpi=350)
            plt.close(fig)

        if RUN_SINGLE_FREQUENCY:
            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            for condition in conditions:
                s = single_df[single_df.condition == condition].sort_values('f_min_Hz')
                ax.plot(s.f_min_Hz, s[col], marker='o', markersize=3, linewidth=1, label=condition)
            ax.set_xscale('log')
            ax.axhline(0, color='0.3', linewidth=.8)
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel(f'Change in {target} RMSE ({unit})')
            ax.set_title(f'{target} single-frequency masking | held-out test')
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT_DIR/f'{target}_single_frequency_ablation.svg')
            fig.savefig(OUT_DIR/f'{target}_single_frequency_ablation.png', dpi=350)
            plt.close(fig)

    print('\nDONE:', OUT_DIR)
    print('IMPORTANT: random controls share overlapping test examples; they are not independent biological replicates.')
    print('IMPORTANT: channel-held-out does not imply independent BATCH-held-out validation.')
    print('IMPORTANT: frequencies are input features; attention operates over latent positions, not direct frequency bins.')


if __name__ == '__main__':
    main()
