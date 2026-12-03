"""Dual-branch attention architecture matching the supplied script's layer order."""
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout, Reshape, Layer, LayerNormalization, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber


@tf.keras.utils.register_keras_serializable(package='EIS')
class SimpleAttention(Layer):
    def __init__(self, units=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dropout_rate = dropout_rate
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
        z = self.dropout(tf.matmul(weights, V), training=training)
        return self.norm(z + self.res_dense(inputs))

    def get_config(self):
        return {**super().get_config(), 'units': self.units, 'dropout_rate': self.dropout_rate}


def build_model(n_features):
    inputs = Input(shape=(n_features,))
    x = Dense(256, activation='relu')(inputs)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Reshape((16, 8))(x)
    da = SimpleAttention(64, name='da_attention')(x)
    glu = SimpleAttention(64, name='glu_attention')(x)
    da_out = Dense(1, name='dopamine')(GlobalAveragePooling1D()(da))
    glu_out = Dense(1, name='glucose')(GlobalAveragePooling1D()(glu))
    model = Model(inputs, [da_out, glu_out], name='Dual_Attention')
    compile_model(model)
    return model


def compile_model(model):
    model.compile(optimizer=Adam(learning_rate=1e-3), loss={'dopamine': Huber(), 'glucose': Huber()})
