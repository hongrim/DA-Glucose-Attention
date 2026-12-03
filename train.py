"""Run random-sample or held-out-channel training from published CSV.

Default 'channel' evaluation is leakage-controlled. This cleaned script is NOT
claimed to numerically reproduce older experiments that used full-data scaling
and/or prediction-error outlier filtering; archived reference scripts preserve
those protocols.
"""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from model import build_model, compile_model

TARGETS = ['DA_nM', 'Glu_mg_dL']
META = ['sample_id', 'channel'] + TARGETS


def targets(Y):
    return {'dopamine': Y[:, 0], 'glucose': Y[:, 1]}


def split_indices(X, Y, ch, mode, split_seed=42):
    indices = np.arange(len(Y))
    if mode == 'channel':
        outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed)
        dev, test = next(outer.split(X, Y, groups=ch))
        inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed+1)
        tri, vali = next(inner.split(X[dev], Y[dev], groups=ch[dev]))
        tr, val = dev[tri], dev[vali]
        assert set(ch[tr]).isdisjoint(ch[val])
        assert set(ch[tr]).isdisjoint(ch[test])
        assert set(ch[val]).isdisjoint(ch[test])
    else:
        tr, test = train_test_split(indices, test_size=0.10, random_state=42)
        # Distinct validation from train, so test remains untouched
        tr, val = train_test_split(tr, test_size=0.10, random_state=split_seed)
    assert len(np.unique(np.r_[tr, val, test])) == len(Y)
    return np.asarray(tr), np.asarray(val), np.asarray(test)


def main(args):
    df = pd.read_csv(args.dataset)
    missing = [k for k in META if k not in df]
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    feature_cols = [c for c in df.columns if c not in META]
    if not feature_cols:
        raise ValueError('No feature columns')
    X = df[feature_cols].to_numpy(dtype='float64')
    Y = df[TARGETS].to_numpy(dtype='float64')
    ch = df['channel'].to_numpy(dtype=int)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('Non-finite values in data')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    tr, val, test = split_indices(X, Y, ch, args.split, args.split_seed)
    sx, sy = StandardScaler(), StandardScaler()
    xtr = sx.fit_transform(X[tr])
    xval, xte = sx.transform(X[val]), sx.transform(X[test])
    ytr = sy.fit_transform(Y[tr])
    yval = sy.transform(Y[val])
    joblib.dump(sx, out/'scaler_X.joblib')
    joblib.dump(sy, out/'scaler_Y.joblib')
    partitions = np.empty(len(df), dtype=object)
    partitions[tr], partitions[val], partitions[test] = 'train', 'validation', 'test'
    manifest = df[META].copy()
    manifest['partition'] = partitions
    manifest.to_csv(out/'split_manifest.csv', index=False)
    model = build_model(X.shape[1])
    if args.pretrain_epochs:
        model.fit(xtr, targets(ytr), validation_data=(xval, targets(yval)),
                  epochs=args.pretrain_epochs, batch_size=args.batch_size, verbose=2)
        compile_model(model)  # optimizer reset, weights retained
    callbacks = [EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
                 ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)]
    hist = model.fit(xtr, targets(ytr), validation_data=(xval, targets(yval)),
                     epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=2)
    model.save(out/'attention_model.keras')
    pd.DataFrame(hist.history).to_csv(out/'training_history.csv', index=False)
    pred_scaled = model.predict(xte, verbose=0)
    pred = sy.inverse_transform(np.column_stack([p.reshape(-1) for p in pred_scaled]))
    results = {
        'protocol': args.split, 'seed': args.seed, 'split_seed': args.split_seed,
        'n_features': X.shape[1], 'n_params': model.count_params(),
        'train_samples': len(tr), 'validation_samples': len(val), 'test_samples': len(test),
        'DA_R2': float(r2_score(Y[test,0], pred[:,0])),
        'DA_RMSE_nM': float(np.sqrt(mean_squared_error(Y[test,0], pred[:,0]))),
        'Glu_R2': float(r2_score(Y[test,1], pred[:,1])),
        'Glu_RMSE_mg_dL': float(np.sqrt(mean_squared_error(Y[test,1], pred[:,1]))),
    }
    pd.DataFrame({'sample_id': df.sample_id.iloc[test].to_numpy(), 'channel': ch[test],
                  'DA_actual_nM': Y[test,0], 'DA_predicted_nM': pred[:,0],
                  'Glu_actual_mg_dL': Y[test,1], 'Glu_predicted_mg_dL': pred[:,1]}).to_csv(out/'test_predictions.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (out/'feature_columns.json').write_text(json.dumps(feature_cols, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='data/preprocessed_dataset.csv')
    parser.add_argument('--split', choices=['channel', 'random'], default='channel')
    parser.add_argument('--out', default='results/channel')
    parser.add_argument('--seed', type=int, default=65)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--pretrain-epochs', type=int, default=500)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=16)
    main(parser.parse_args())
