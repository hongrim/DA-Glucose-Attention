"""Faithful reproduction of the user's original two-stage attention training.

Runs classical baselines, a plain MLP, a dual-branch no-attention model, and the
original Attention architecture on the ORIGINAL random 90/10 sample split.

IMPORTANT: This is a REPRODUCTION/DIAGNOSTIC, not leakage-free evidence.
- StandardScaler fits the full dataset (matches the user's original code).
- Original feature Cartesian combinations can overlap across train/validation.
- The original attention-driven outlier filter favors the attention architecture.
- Validation set is used for early stopping and performance reporting.
For final publication, repeat comparison using independent electrode/batch holdout.
"""
import os
os.environ['TF_DETERMINISTIC_OPS'] = '1'
import random, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout, Reshape, GlobalAveragePooling1D, Layer, LayerNormalization, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ============================= USER SETTINGS =============================
DOP_FILE = r'D:\실험\impedance\20250710\zl\dopa02341.xlsx'
GLU_FILE = r'D:\실험\impedance\20250710\zl\glu02341.xlsx'
OUT_DIR = Path('baseline_faithful_original_results')
SEEDS = [65]   # For EXACT original first-run behavior start with [65]; later use [65,66,67,68,69].
TRAIN_ALL_ON_ATTENTION_CLEAN = True  # matches original filter; attention-dependent and therefore biased
PRETRAIN_EPOCHS = 500
FINETUNE_EPOCHS = 500
BATCH_SIZE = 16
# ========================================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


class SimpleAttention(Layer):
    """Matches original attention operation, including residual and normalization."""
    def __init__(self, units, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.units, self.dropout_rate = units, dropout_rate
        self.q_dense = Dense(units)
        self.k_dense = Dense(units)
        self.v_dense = Dense(units)
        self.res_dense = Dense(units)
        self.dropout = Dropout(dropout_rate)
        self.norm = LayerNormalization()

    def call(self, inputs, training=None):
        Q, K, V = self.q_dense(inputs), self.k_dense(inputs), self.v_dense(inputs)
        scores = tf.matmul(Q, K, transpose_b=True) / tf.math.sqrt(tf.cast(self.units, tf.float32))
        weights = tf.nn.softmax(scores, axis=-1)
        output = self.dropout(tf.matmul(weights, V), training=training)
        return self.norm(output + self.res_dense(inputs))

    def get_config(self):
        config = super().get_config()
        config.update(units=self.units, dropout_rate=self.dropout_rate)
        return config


def load_and_process(file_z, file_p):
    # Exactly as user's original code: original row order, original mask applied to both sheets.
    df_z = pd.read_excel(file_z, sheet_name='Z')
    df_p = pd.read_excel(file_p, sheet_name='phase')
    for df in [df_z, df_p]:
        df.columns = [str(col).lower() for col in df.columns]
    freq_mask = (df_z['frequency'] >= 1) & (df_z['frequency'] <= 1000)
    return df_z[freq_mask].reset_index(drop=True), df_p[freq_mask].reset_index(drop=True)


def subtract_zero(df):
    df_new = df.copy()
    ref = {}
    for col in df.columns:
        if col == 'frequency':
            continue
        try:
            c, ch = col.split('-')
            if float(c) == 0:
                ref[ch] = df[col].values
        except (ValueError, TypeError):
            continue
    for col in df.columns:
        if col == 'frequency':
            continue
        try:
            _, ch = col.split('-')
            if ch in ref:
                df_new[col] = df[col] - ref[ch]
        except (ValueError, TypeError):
            continue
    return df_new


def extract_feature_dict(df_z, df_p):
    feature_dict = {}
    for col in df_z.columns:
        if col == 'frequency':
            continue
        try:
            conc, ch = col.split('-')
            conc = float(conc)
            if col in df_p.columns:
                if ch not in feature_dict:
                    feature_dict[ch] = {}
                feature_dict[ch][conc] = np.concatenate([df_z[col].values, df_p[col].values])
        except (ValueError, TypeError):
            continue
    return feature_dict


def prepare_data():
    dz, dp = load_and_process(DOP_FILE, DOP_FILE)
    gz, gp = load_and_process(GLU_FILE, GLU_FILE)
    dop = extract_feature_dict(subtract_zero(dz), subtract_zero(dp))
    glu = extract_feature_dict(subtract_zero(gz), subtract_zero(gp))
    # Original code iterated a SET in its native order (do not sort here).
    shared_channels = set(dop) & set(glu)
    X_list, Y_list, meta_list = [], [], []
    for ch in shared_channels:
        for dop_c in dop[ch]:
            for glu_c in glu[ch]:
                X_list.append(np.concatenate([dop[ch][dop_c], glu[ch][glu_c]]))
                Y_list.append([dop_c, glu_c])
                meta_list.append(int(ch))
    X, Y, channels = np.array(X_list), np.array(Y_list), np.array(meta_list)
    ch_role = ((channels - 1) % 8)
    group_id = (channels - 1) // 8
    meta_encoded = np.hstack([to_categorical(ch_role, 8),
                              to_categorical(group_id, num_classes=group_id.max()+1)])
    X_aug = np.hstack([X, meta_encoded])
    sx, sy = StandardScaler(), StandardScaler()
    X_scaled = sx.fit_transform(X_aug)   # deliberate: faithful to original, NOT publication-grade
    Y_scaled = sy.fit_transform(Y)
    idx = np.arange(len(Y))
    i_train, i_val = train_test_split(idx, test_size=0.1, random_state=42)
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    joblib.dump(sx, OUT_DIR/'scaler_X.joblib')
    joblib.dump(sy, OUT_DIR/'scaler_Y.joblib')
    pd.DataFrame({'index':idx, 'channel':channels,
                  'set':np.where(np.isin(idx, i_train), 'train','validation')}).to_csv(OUT_DIR/'split.csv',index=False)
    print('Samples:',len(Y),'Channels:',len(shared_channels),'Input:',X_aug.shape[1]);
    print('Original split:',len(i_train),'train /',len(i_val),'validation')
    return X_scaled[i_train], X_scaled[i_val], Y_scaled[i_train], Y_scaled[i_val], channels[i_train], sy


def original_filter(y_true, y_pred, channels, z_thresh=1.5):
    # Exact original filter: channel-level mean of 2-target per-row RMSE.
    channel_rmse = {}
    for ch in np.unique(channels):
        idx = channels == ch
        if np.sum(idx) < 2:
            continue
        rmse = np.sqrt(np.mean((y_true[idx] - y_pred[idx])**2, axis=1))
        channel_rmse[ch] = np.mean(rmse)
    vals = np.array(list(channel_rmse.values()))
    std = np.std(vals)
    if std == 0:
        return np.ones(len(channels),dtype=bool)
    z_scores = (vals - np.mean(vals)) / std
    keep = [ch for ch,z in zip(channel_rmse.keys(),z_scores) if np.abs(z) <= z_thresh]
    return np.array([ch in keep for ch in channels])


def build_model(input_dim, variant):
    inputs = Input(shape=(input_dim,))
    x = Dense(256, activation='relu')(inputs)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    if variant == 'MLP':
        dop_out = Dense(1,name='dopamine')(x)
        glu_out = Dense(1,name='glucose')(x)
    else:
        seq = Reshape((16,8))(x)
        def branch(name):
            if variant == 'Attention':
                h = SimpleAttention(64,name=name+'_attention')(seq)
            elif variant == 'NoAttention':
                # Controls for projected features/residual/norm but no QK mixing.
                h = Dense(64,name=name+'_v')(seq)
                residual = Dense(64,name=name+'_res')(seq)
                h = LayerNormalization()(Add()([Dropout(0.1)(h),residual]))
            else:
                raise ValueError(variant)
            return Dense(1,name=name)(GlobalAveragePooling1D()(h))
        dop_out, glu_out = branch('dopamine'), branch('glucose')
    model = Model(inputs, [dop_out, glu_out], name=variant)
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss={'dopamine':Huber(),'glucose':Huber()})
    return model


def predict_scaled(model,X):
    p = model.predict(X,verbose=0)
    return np.hstack(p)


def report(name, ytrue, ypred, seed=None, params=np.nan):
    return {'Model':name,'Seed':seed,'Parameters':params,
            'DA_R2':r2_score(ytrue[:,0],ypred[:,0]),
            'DA_RMSE':np.sqrt(mean_squared_error(ytrue[:,0],ypred[:,0])),
            'Glu_R2':r2_score(ytrue[:,1],ypred[:,1]),
            'Glu_RMSE':np.sqrt(mean_squared_error(ytrue[:,1],ypred[:,1]))}


def train_two_stage(model,Xtr,Ytr,Xval,Yval,mask):
    # Pre-training: exactly 500 epochs, NO early stopping (as original).
    model.fit(Xtr,{'dopamine':Ytr[:,0],'glucose':Ytr[:,1]},
              validation_data=(Xval,{'dopamine':Yval[:,0],'glucose':Yval[:,1]}),
              epochs=PRETRAIN_EPOCHS,batch_size=BATCH_SIZE,verbose=0)
    # Recompile (restarts optimizer state), but retains learned weights.
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss={'dopamine':Huber(),'glucose':Huber()})
    cb=[EarlyStopping(monitor='val_loss',patience=30,restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=5,verbose=0)]
    model.fit(Xtr[mask],{'dopamine':Ytr[mask,0],'glucose':Ytr[mask,1]},
              validation_data=(Xval,{'dopamine':Yval[:,0],'glucose':Yval[:,1]}),
              epochs=FINETUNE_EPOCHS,batch_size=BATCH_SIZE,callbacks=cb,verbose=0)
    return model


def main():
    set_seed(65)
    Xtr,Xval,Ytr,Yval,chtr,sy=prepare_data()
    true=sy.inverse_transform(Yval)
    rec=[]
    for seed in SEEDS:
        # First build and pretrain the ORIGINAL attention model to derive the same channel filter.
        tf.keras.backend.clear_session();set_seed(seed)
        attention=build_model(Xtr.shape[1],'Attention')
        attention.fit(Xtr,{'dopamine':Ytr[:,0],'glucose':Ytr[:,1]},
                      validation_data=(Xval,{'dopamine':Yval[:,0],'glucose':Yval[:,1]}),
                      epochs=PRETRAIN_EPOCHS,batch_size=BATCH_SIZE,verbose=0)
        pred_tr=sy.inverse_transform(predict_scaled(attention,Xtr))
        mask=original_filter(sy.inverse_transform(Ytr),pred_tr,chtr)
        print('Seed',seed,'original attention filter kept',int(mask.sum()),'/',len(mask),'training samples')
        pd.DataFrame({'channel':chtr,'kept':mask}).to_csv(OUT_DIR/f'train_filter_seed{seed}.csv',index=False)

        # Original attention fine tuning continues on SAME pretrained weights.
        attention.compile(optimizer=Adam(learning_rate=1e-3),
                          loss={'dopamine':Huber(),'glucose':Huber()})
        cb=[EarlyStopping(monitor='val_loss',patience=30,restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=5,verbose=0)]
        attention.fit(Xtr[mask],{'dopamine':Ytr[mask,0],'glucose':Ytr[mask,1]},
                      validation_data=(Xval,{'dopamine':Yval[:,0],'glucose':Yval[:,1]}),
                      epochs=FINETUNE_EPOCHS,batch_size=BATCH_SIZE,callbacks=cb,verbose=0)
        pred=sy.inverse_transform(predict_scaled(attention,Xval))
        rec.append(report('Attention',true,pred,seed,attention.count_params()))
        attention.save(OUT_DIR/f'Attention_seed{seed}.keras')
        print('Attention',seed, 'DA:',rec[-1]['DA_RMSE'],'Glu:',rec[-1]['Glu_RMSE'])

        # Baselines receive SAME train channels selected by Attention, but those filters
        # are attention-derived: for manuscript use a model-independent filter instead.
        train_mask=mask if TRAIN_ALL_ON_ATTENTION_CLEAN else np.ones(len(Ytr),dtype=bool)
        for variant in ['MLP','NoAttention']:
            tf.keras.backend.clear_session();set_seed(seed)
            m=build_model(Xtr.shape[1],variant)
            # Same two-stage recipe and same mask. Pretraining on all train.
            train_two_stage(m,Xtr,Ytr,Xval,Yval,train_mask)
            pred=sy.inverse_transform(predict_scaled(m,Xval))
            rec.append(report(variant,true,pred,seed,m.count_params()))
            m.save(OUT_DIR/f'{variant}_seed{seed}.keras')
            print(variant,seed,'DA:',rec[-1]['DA_RMSE'],'Glu:',rec[-1]['Glu_RMSE'])

        # Traditional baseline models get the same second-stage training subset.
        traditional={
            'PCR':make_pipeline(PCA(n_components=2),LinearRegression()),
            'PLSR':PLSRegression(n_components=2),
            'SVR_linear':MultiOutputRegressor(SVR(kernel='linear',C=1.0)),
            'SVR_rbf':MultiOutputRegressor(SVR(kernel='rbf',C=10,epsilon=0.1)),
            'RF':RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1)
        }
        for name,reg in traditional.items():
            reg.fit(Xtr[train_mask],Ytr[train_mask])
            pred=sy.inverse_transform(reg.predict(Xval))
            rec.append(report(name,true,pred,seed))
            print(name,seed,'DA:',rec[-1]['DA_RMSE'],'Glu:',rec[-1]['Glu_RMSE'])
    df=pd.DataFrame(rec)
    summary=df.groupby('Model',sort=False).agg(
        Runs=('DA_RMSE','size'),Parameters=('Parameters','mean'),
        DA_R2_mean=('DA_R2','mean'),DA_R2_sd=('DA_R2','std'),
        DA_RMSE_mean=('DA_RMSE','mean'),DA_RMSE_sd=('DA_RMSE','std'),
        Glu_R2_mean=('Glu_R2','mean'),Glu_R2_sd=('Glu_R2','std'),
        Glu_RMSE_mean=('Glu_RMSE','mean'),Glu_RMSE_sd=('Glu_RMSE','std')).reset_index()
    with pd.ExcelWriter(OUT_DIR/'results.xlsx') as writer:
        df.to_excel(writer,sheet_name='Runs',index=False)
        summary.to_excel(writer,sheet_name='Summary',index=False)
    print('\n',summary.to_string(index=False))
    print('Saved:',(OUT_DIR/'results.xlsx').resolve())
    print('WARNING: reproduction of original validation protocol; not independent test evidence.')

if __name__=='__main__':
    main()
