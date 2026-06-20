# ==============================================================================
# AMDF-Net — COMPLETE ABLATION STUDY (A0-A7)
# Paper: "AMDF-Net: Adaptive Multi-Domain Fusion Network for CPU Utilization
#         Forecasting and Proactive Load Balancing in Cloud IaaS"
#
# ABLATION CONFIGURATIONS:
#   A0: Full AMDF-Net (reference)
#   A1: No Series Decomposition
#   A2: No EF-CRSA (cross-resource sparse attention)
#   A3: No FFT frequency-domain attention
#   A4: No ALG Gate (fixed 50/50 fusion)
#   A5: No AR Highway
#   A6: No BiGRU (temporal encoder)
#   A7: Univariate (CPU only, no auxiliary features)
#
# EXPECTED RESULTS (from paper, seed=42):
#   A0: R²=0.966957, RMSE=1.541874, MAE=1.145610, MAPE=2.9303%
#   A1: R²=0.966305, RMSE=1.557000, MAE=1.154641, MAPE=2.9446%
#   A2: R²=0.966451, RMSE=1.553634, MAE=1.159472, MAPE=2.9777%
#   A3: R²=0.965517, RMSE=1.575110, MAE=1.174662, MAPE=3.0141%
#   A4: R²=0.965493, RMSE=1.575659, MAE=1.173186, MAPE=3.0035%
#   A5: R²=0.966415, RMSE=1.554471, MAE=1.155815, MAPE=2.9572%
#   A6: R²=0.965043, RMSE=1.585893, MAE=1.179772, MAPE=3.0195%
#   A7: R²=0.965445, RMSE=1.576765, MAE=1.172765, MAPE=3.0076%
#
# DATASET: Alibaba Cluster Trace 2018
#   URL: https://github.com/alibaba/clusterdata
#   File: machine_usage_days_1_to_8_grouped_10_seconds.csv
#
# SETTINGS:
#   lr=0.0003, clipnorm=1.0, batch=32, epochs=45
#   patience=8, reduce_patience=6, min_lr=1e-5
#   Huber loss (delta=1.0), seed=42
#
# RUNTIME: ~3.5-4 hours on Colab T4 GPU
#
# USAGE (Google Colab):
#   1. Mount Google Drive
#   2. Update DATA_PATH and SAVE_DIR below
#   3. Run all cells
# ==============================================================================

# ── GOOGLE COLAB: Uncomment if running on Colab ──────────────────────────────
# from google.colab import drive
# drive.mount("/content/drive", force_remount=True)

import warnings; warnings.filterwarnings("ignore")
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import Huber
from tensorflow.keras.layers import (
    Input, Dense, GRU, Conv1D, MaxPooling1D,
    Layer, Bidirectional, Concatenate,
    GlobalAveragePooling1D, Lambda,
    Multiply, Add, AveragePooling1D, Flatten
)

# ── PATHS — UPDATE THESE ─────────────────────────────────────────────────────
DATA_PATH = "/content/drive/MyDrive/research work/Alibaba dataset/machine_usage_days_1_to_8_grouped_10_seconds.csv"
SAVE_DIR  = "/content/drive/MyDrive/research work/Results/Ablation_Final/"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── REPRODUCIBILITY ───────────────────────────────────────────────────────────
SEED = 42
tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ==============================================================================
# STEP 1 — LEAK-FREE DATA PREPROCESSING
# Scaler fitted on train portion ONLY — no data leakage
# ==============================================================================
print("="*65)
print("  STEP 1: Loading and preprocessing data (leak-free)")
print("="*65)

df       = pd.read_csv(DATA_PATH)
features = ["mem_util_percent", "net_in", "net_out",
            "disk_io_percent", "cpu_util_percent"]
data     = df[features].values.astype(np.float32)

TARGET_IDX = 4   # cpu_util_percent is the prediction target
SEQ_LEN    = 100

n_raw     = len(data)
train_raw = int(n_raw * 0.80)
print(f"  Total rows  : {n_raw:,}")
print(f"  Train rows  : {train_raw:,} (80%)")
print(f"  Test rows   : {n_raw - train_raw:,} (20%)")

# Fit scalers on training data only
feature_scaler = MinMaxScaler(feature_range=(0, 1))
feature_scaler.fit(data[:train_raw])

target_scaler = MinMaxScaler(feature_range=(0, 1))
target_scaler.fit(data[:train_raw, TARGET_IDX].reshape(-1, 1))

print(f"  ✅ Scalers fitted on train only — NO data leakage")

# Apply train-fitted scalers to full series
scaled_data = feature_scaler.transform(data)

# Build sliding window sequences
X, y = [], []
for i in range(len(scaled_data) - SEQ_LEN):
    X.append(scaled_data[i:i + SEQ_LEN, :])
    y.append(scaled_data[i + SEQ_LEN, TARGET_IDX])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

split    = int(len(X) * 0.80)
X_train  = X[:split];  y_train = y[:split]
X_test   = X[split:];  y_test  = y[split:]

print(f"  Train sequences: {X_train.shape}")
print(f"  Test sequences : {X_test.shape}")

# ==============================================================================
# STEP 2 — CUSTOM LAYERS
# All five architectural components of AMDF-Net
# ==============================================================================

class SeriesDecomposition(Layer):
    """
    Stage 0: DLinear-style series decomposition.
    Splits CPU signal into trend (moving average) and seasonal (residual).
    kernel_size=25 corresponds to a 250-second moving average window.
    """
    def __init__(self, kernel_size=25, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def build(self, input_shape):
        self.pool = AveragePooling1D(
            pool_size=self.kernel_size, strides=1, padding='same')
        super().build(input_shape)

    def call(self, x):
        trend    = self.pool(x)
        seasonal = x - trend
        return [trend, seasonal]

    def compute_output_shape(self, input_shape):
        return [input_shape, input_shape]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"kernel_size": self.kernel_size})
        return cfg


class SparseCrossAttention(Layer):
    """
    Stage 1: Enhanced Feature Cross-Resource Sparse Attention (EF-CRSA).
    Query = seasonal CPU signal; Key/Value = auxiliary features (mem, net, disk).
    Top-k sparsity: k = max(8, seq_len // 6).
    embed_dim=32 balances expressiveness and parameter efficiency.
    """
    def __init__(self, embed_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.W_q = Dense(self.embed_dim)
        self.W_k = Dense(self.embed_dim)
        self.W_v = Dense(self.embed_dim)
        super().build(input_shape)

    def call(self, x):
        q, kv  = x
        sl     = tf.shape(q)[1]
        k_val  = tf.maximum(8, sl // 6)
        Q = self.W_q(q)
        K = self.W_k(kv)
        V = self.W_v(kv)
        scale  = tf.math.sqrt(tf.cast(self.embed_dim, tf.float32))
        scores = tf.matmul(Q, K, transpose_b=True) / scale
        topk, _  = tf.math.top_k(scores, k=k_val)
        threshold = tf.reduce_min(topk, axis=-1, keepdims=True)
        mask      = tf.cast(scores >= threshold, dtype=scores.dtype)
        sparse_scores = scores * mask + -1e9 * (1.0 - mask)
        return tf.matmul(tf.nn.softmax(sparse_scores, axis=-1), V)

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][1], self.embed_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim})
        return cfg


class FrequencyDomainAttention(Layer):
    """
    Stage 2B: Learnable frequency-domain attention.
    Applies trainable spectral mask to rFFT of seasonal component.
    Gate range [0.1, 0.9] prevents complete frequency suppression.
    65 frequency bins for seq_len=100 (T_pad=128).
    """
    def build(self, input_shape):
        self.T      = input_shape[1]
        self.T_pad  = 2 ** int(np.ceil(np.log2(self.T)))
        self.n_freq = self.T_pad // 2 + 1
        self.freq_mask = self.add_weight(
            name="fm",
            shape=(self.n_freq,),
            initializer="ones",
            trainable=True)
        super().build(input_shape)

    def call(self, x):
        xs = tf.squeeze(x, axis=-1)
        xp = tf.pad(xs, [[0, 0], [0, self.T_pad - self.T]])
        xf = tf.signal.rfft(xp)
        g  = tf.cast(0.1 + 0.9 * tf.sigmoid(self.freq_mask), tf.complex64)
        xt = tf.signal.irfft(xf * g)[:, :self.T]
        return tf.expand_dims(xt, axis=-1)

    def compute_output_shape(self, input_shape):
        return input_shape


class DecayARHighway(Layer):
    """
    Stage 5a: Decay Autoregressive Highway.
    Learnable exponentially-decaying weighted sum of trend component.
    decay=0.93 gives ~14-step (140-second) effective half-life,
    matching typical cloud workload fluctuation timescales.
    """
    def __init__(self, seq_len, decay=0.93, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.decay   = decay

    def build(self, input_shape):
        init = np.array(
            [self.decay ** (self.seq_len - i - 1)
             for i in range(self.seq_len)],
            dtype=np.float32)
        self.ar_w = self.add_weight(
            name="arw",
            shape=(self.seq_len,),
            initializer=tf.keras.initializers.Constant(init),
            trainable=True)
        self.ar_b = self.add_weight(
            name="arb",
            shape=(1,),
            initializer="zeros",
            trainable=True)
        super().build(input_shape)

    def call(self, x):
        cf = tf.squeeze(x, axis=-1)
        w  = tf.nn.softmax(self.ar_w)
        return tf.reduce_sum(cf * w, axis=1, keepdims=True) + self.ar_b

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "decay": self.decay})
        return cfg


# ==============================================================================
# STEP 3 — MODEL BUILDERS (A0-A7)
# ==============================================================================

def build_A0_full():
    """A0: Full AMDF-Net — all 5 stages + decomposition + AR + linear branch."""
    inp      = Input(shape=(SEQ_LEN, 5))
    cpu_q    = Lambda(lambda z: z[:, :, 4:5])(inp)   # CPU channel
    ctx      = Lambda(lambda z: z[:, :, :4])(inp)    # auxiliary channels

    # Stage 0: Series Decomposition
    trend, seasonal = SeriesDecomposition(25)(cpu_q)

    # Stage 1: EF-CRSA
    crsa  = SparseCrossAttention(32)([seasonal, ctx])
    fused = Concatenate()([crsa, ctx])

    # Stage 2A: Multi-scale CNN + BiGRU
    c3    = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5    = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool  = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))

    # Stage 2B: Frequency-domain attention
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))

    # Stage 3: ALG Gate — range [0.1, 0.9] prevents degenerate routing
    gate  = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(fused))
    gamma = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t   = Multiply()([t_feat, gamma])
    w_f   = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])

    # Stage 4: Deep forecast head
    d_out = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))

    # Stage 5a: DecayAR Highway on trend
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)

    # Stage 5b: DLinear-style linear branch
    trend_lin    = Dense(1)(Flatten()(trend))
    seasonal_lin = Dense(1)(Flatten()(seasonal))
    lin_out      = Add()([trend_lin, seasonal_lin])

    # Additive fusion of all three output paths
    output = Add()([d_out, ar_out, lin_out])
    return Model(inp, output, name="A0_Full_AMDF_Net")


def build_A1_no_decomp():
    """A1: Remove series decomposition — falls back to pre-decomp architecture."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)
    ctx    = Lambda(lambda z: z[:, :, :4])(inp)

    crsa   = SparseCrossAttention(32)([cpu_q, ctx])
    fused  = Concatenate()([crsa, ctx])
    c3     = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(cpu_q)))
    gate   = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(fused))
    gamma  = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t    = Multiply()([t_feat, gamma])
    w_f    = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])
    d_out  = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(cpu_q)
    return Model(inp, Add()([d_out, ar_out]), name="A1_No_Decomposition")


def build_A2_no_crsa():
    """A2: Remove EF-CRSA — no cross-resource sparse attention."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    c3     = Conv1D(32, 3, activation='relu', padding='same')(inp)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(inp)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))
    gate   = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(inp))
    gamma  = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t    = Multiply()([t_feat, gamma])
    w_f    = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])
    d_out  = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, ar_out, Add()([t_lin, s_lin])]),
                 name="A2_No_EF_CRSA")


def build_A3_no_fft():
    """A3: Remove frequency-domain attention (Stage 2B)."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)
    ctx    = Lambda(lambda z: z[:, :, :4])(inp)

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    crsa   = SparseCrossAttention(32)([seasonal, ctx])
    fused  = Concatenate()([crsa, ctx])
    c3     = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    # No f_feat, no gate — only temporal pathway
    d_out  = Dense(1)(Dense(16, activation='relu')(t_feat))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, ar_out, Add()([t_lin, s_lin])]),
                 name="A3_No_FFT")


def build_A4_no_alg():
    """A4: Remove ALG Gate — fixed 50/50 fusion of temporal and frequency."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)
    ctx    = Lambda(lambda z: z[:, :, :4])(inp)

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    crsa   = SparseCrossAttention(32)([seasonal, ctx])
    fused  = Concatenate()([crsa, ctx])
    c3     = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))
    merged = Add()([t_feat, f_feat])   # fixed equal-weight fusion
    d_out  = Dense(1)(Dense(16, activation='relu')(merged))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, ar_out, Add()([t_lin, s_lin])]),
                 name="A4_No_ALG_Gate")


def build_A5_no_ar():
    """A5: Remove DecayAR Highway shortcut (Stage 5a)."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)
    ctx    = Lambda(lambda z: z[:, :, :4])(inp)

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    crsa   = SparseCrossAttention(32)([seasonal, ctx])
    fused  = Concatenate()([crsa, ctx])
    c3     = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))
    gate   = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(fused))
    gamma  = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t    = Multiply()([t_feat, gamma])
    w_f    = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])
    d_out  = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))
    # No AR highway
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, Add()([t_lin, s_lin])]),
                 name="A5_No_AR_Highway")


def build_A6_no_bigru():
    """A6: Remove BiGRU — replace with GlobalAveragePooling for temporal encoding."""
    inp    = Input(shape=(SEQ_LEN, 5))
    cpu_q  = Lambda(lambda z: z[:, :, 4:5])(inp)
    ctx    = Lambda(lambda z: z[:, :, :4])(inp)

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    crsa   = SparseCrossAttention(32)([seasonal, ctx])
    fused  = Concatenate()([crsa, ctx])
    c3     = Conv1D(32, 3, activation='relu', padding='same')(fused)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(fused)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    # No BiGRU — use pooling only
    t_feat = Dense(32, activation='relu')(GlobalAveragePooling1D()(pool))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))
    gate   = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(fused))
    gamma  = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t    = Multiply()([t_feat, gamma])
    w_f    = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])
    d_out  = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, ar_out, Add()([t_lin, s_lin])]),
                 name="A6_No_BiGRU")


def build_A7_univariate():
    """A7: Univariate — CPU only, no auxiliary features (no cross-resource context)."""
    inp    = Input(shape=(SEQ_LEN, 1))   # CPU only
    cpu_q  = inp

    trend, seasonal = SeriesDecomposition(25)(cpu_q)
    c3     = Conv1D(32, 3, activation='relu', padding='same')(inp)
    c5     = Conv1D(32, 5, activation='relu', padding='same')(inp)
    pool   = MaxPooling1D(2)(Concatenate()([c3, c5]))
    bigru  = Bidirectional(
        GRU(64, return_sequences=False, activation='tanh'))(pool)
    t_feat = Dense(32, activation='relu')(
        Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
    f_feat = Dense(32, activation='relu')(
        GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))
    gate   = GlobalAveragePooling1D()(Conv1D(1, 3, padding='same')(inp))
    gamma  = Lambda(lambda z: 0.1 + 0.8 * tf.sigmoid(z))(gate)
    w_t    = Multiply()([t_feat, gamma])
    w_f    = Multiply()([f_feat, Lambda(lambda z: 1.0 - z)(gamma)])
    d_out  = Dense(1)(Dense(16, activation='relu')(Add()([w_t, w_f])))
    ar_out = DecayARHighway(SEQ_LEN, 0.93)(trend)
    t_lin  = Dense(1)(Flatten()(trend))
    s_lin  = Dense(1)(Flatten()(seasonal))
    return Model(inp, Add()([d_out, ar_out, Add()([t_lin, s_lin])]),
                 name="A7_Univariate")


# ==============================================================================
# STEP 4 — TRAIN AND EVALUATE FUNCTION
# ==============================================================================

def run_experiment(builder_fn, name, univariate=False):
    """
    Build, train, and evaluate one ablation configuration.
    Returns a dict of all metrics.
    """
    # Fresh session + seeds for full reproducibility
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    model    = builder_fn()
    n_params = model.count_params()

    model.compile(
        optimizer=Adam(learning_rate=0.0003, clipnorm=1.0),
        loss=Huber(delta=1.0))

    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"  Parameters: {n_params:,}")
    print(f"{'='*65}")

    # A7 uses CPU channel only
    Xtr = X_train[:, :, 4:5] if univariate else X_train
    Xte = X_test[:,  :, 4:5] if univariate else X_test

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=6, min_lr=1e-5, verbose=0)
    ]

    history = model.fit(
        Xtr, y_train,
        epochs=45,
        batch_size=32,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=0)

    best_val   = min(history.history['val_loss'])
    best_epoch = history.history['val_loss'].index(best_val) + 1
    stopped_at = len(history.history['loss'])

    # Evaluate on test set
    pred_scaled = model.predict(Xte, verbose=0)
    pred_cpu    = target_scaler.inverse_transform(pred_scaled)
    act_cpu     = target_scaler.inverse_transform(y_test.reshape(-1, 1))

    r2   = r2_score(act_cpu, pred_cpu)
    mse  = mean_squared_error(act_cpu, pred_cpu)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(act_cpu, pred_cpu)
    mape = np.mean(np.abs((act_cpu - pred_cpu) / (act_cpu + 1e-10))) * 100

    print(f"  R²={r2:.6f} | MSE={mse:.6f} | RMSE={rmse:.6f} | "
          f"MAE={mae:.6f} | MAPE={mape:.4f}%")
    print(f"  Best epoch: {best_epoch}/{stopped_at}")

    return {
        "Experiment": name,
        "Params":     n_params,
        "R2":         round(r2,   6),
        "MSE":        round(mse,  6),
        "RMSE":       round(rmse, 6),
        "MAE":        round(mae,  6),
        "MAPE":       round(mape, 4),
        "best_epoch": best_epoch,
        "stopped_at": stopped_at,
        "best_val":   round(best_val, 6),
    }


# ==============================================================================
# STEP 5 — RUN ALL 8 ABLATION EXPERIMENTS
# ==============================================================================
print("\n" + "="*65)
print("  STARTING ABLATION STUDY — 8 experiments")
print("  Estimated time: 3.5-4 hours on Colab T4 GPU")
print("="*65)

experiments = [
    (build_A0_full,        "A0: Full AMDF-Net (reference)", False),
    (build_A1_no_decomp,   "A1: No Series Decomposition",   False),
    (build_A2_no_crsa,     "A2: No EF-CRSA",               False),
    (build_A3_no_fft,      "A3: No FFT Attention",          False),
    (build_A4_no_alg,      "A4: No ALG Gate",               False),
    (build_A5_no_ar,       "A5: No AR Highway",             False),
    (build_A6_no_bigru,    "A6: No BiGRU",                  False),
    (build_A7_univariate,  "A7: Univariate (CPU only)",     True),
]

results = []
for builder, name, is_uni in experiments:
    r = run_experiment(builder, name, univariate=is_uni)
    results.append(r)


# ==============================================================================
# STEP 6 — SUMMARY AND INTERPRETATION
# ==============================================================================
print("\n" + "="*90)
print("  ABLATION STUDY RESULTS SUMMARY")
print("="*90)

df_results = pd.DataFrame(results)
print(df_results[["Experiment","Params","R2","MSE","RMSE","MAE","MAPE"]]
      .to_string(index=False))

print("\n" + "="*65)
print("  COMPONENT IMPORTANCE (vs A0 full model)")
print("="*65)

full = results[0]
for r in results[1:]:
    dr2   = full['R2']   - r['R2']
    drmse = r['RMSE']    - full['RMSE']
    verdict = "CONTRIBUTES ✅" if dr2 > 0 else "minimal/negative ⚠️"
    print(f"  {r['Experiment']:<28}: "
          f"R²↓{dr2:+.6f} | RMSE+{drmse:+.6f} → {verdict}")

# Rank by RMSE increase
print("\n  Ranked by RMSE increase (most → least critical):")
ranked = sorted(results[1:], key=lambda x: x['RMSE'] - full['RMSE'], reverse=True)
for i, r in enumerate(ranked, 1):
    d = r['RMSE'] - full['RMSE']
    print(f"  {i}. {r['Experiment']:<28}: ΔRMSE=+{d:.4f}")


# ==============================================================================
# STEP 7 — SAVE RESULTS
# ==============================================================================
csv_path = os.path.join(SAVE_DIR, "ablation_results_complete.csv")
df_results.to_csv(csv_path, index=False)
print(f"\n✅ Results saved to: {csv_path}")


# ==============================================================================
# STEP 8 — GENERATE FIGURE 5 (Publication Quality)
# ==============================================================================
print("\nGenerating Figure 5...")

configs_short = ["A0","A1","A2","A3","A4","A5","A6","A7"]
r2s    = [r['R2']   for r in results]
rmses  = [r['RMSE'] for r in results]
maes   = [r['MAE']  for r in results]
mapes  = [r['MAPE'] for r in results]
dr2s   = [0] + [full['R2']   - r['R2']   for r in results[1:]]
drmses = [0] + [r['RMSE']    - full['RMSE'] for r in results[1:]]
dmaes  = [0] + [r['MAE']     - full['MAE']  for r in results[1:]]

def bar_color(i):
    if i == 0:           return "#7B2D8B"   # purple — full model
    if drmses[i] == max(drmses): return "#C0392B"  # red — most critical
    if drmses[i] >= sorted(drmses)[-3]: return "#E67E22"  # orange — important
    return "#5DADE2"                         # blue — contributing

colors = [bar_color(i) for i in range(8)]

fig, axes = plt.subplots(2, 2, figsize=(18, 13))
fig.suptitle(
    "AMDF-Net Ablation Study — Alibaba Cluster Trace 2018 (Leak-Free, seed=42)\n"
    "Each configuration removes one architectural component from the full model (A0).\n"
    "Red/orange values = degradation vs A0 reference.",
    fontsize=11, fontweight='bold', y=0.99)

# ── R² ────────────────────────────────────────────────────────────────────────
ax = axes[0, 0]
bars = ax.bar(configs_short, r2s, color=colors,
              edgecolor='black', linewidth=0.9, width=0.6)
ax.set_ylim(0.9642, 0.9676)
ax.set_title("R² (↑ higher is better)", fontsize=12, fontweight='bold')
ax.set_ylabel("R²", fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, val, d in zip(bars, r2s, dr2s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.000015,
            f"{val:.6f}", ha='center', va='bottom', fontsize=7.5,
            fontweight='bold', color='#7B2D8B' if d==0 else 'black')
    if d > 0:
        ax.text(bar.get_x()+bar.get_width()/2, 0.96425,
                f"−{d:.4f}", ha='center', va='bottom',
                fontsize=7, color='#C0392B', style='italic')
ax.axhline(y=r2s[0], color='#7B2D8B', linestyle='--',
           linewidth=1.2, alpha=0.6, label=f'A0 = {r2s[0]:.6f}')
ax.legend(fontsize=9)

# ── RMSE ──────────────────────────────────────────────────────────────────────
ax = axes[0, 1]
bars = ax.bar(configs_short, rmses, color=colors,
              edgecolor='black', linewidth=0.9, width=0.6)
ax.set_ylim(1.528, 1.600)
ax.set_title("RMSE (↓ lower is better)", fontsize=12, fontweight='bold')
ax.set_ylabel("RMSE", fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, val, d in zip(bars, rmses, drmses):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
            f"{val:.4f}", ha='center', va='bottom', fontsize=7.5,
            fontweight='bold', color='#7B2D8B' if d==0 else 'black')
    if d > 0:
        ax.text(bar.get_x()+bar.get_width()/2, 1.529,
                f"+{d:.4f}", ha='center', va='bottom',
                fontsize=7, color='#C0392B', style='italic')
ax.axhline(y=rmses[0], color='#7B2D8B', linestyle='--',
           linewidth=1.2, alpha=0.6, label=f'A0 = {rmses[0]:.4f}')
ax.legend(fontsize=9)

# ── MAE ───────────────────────────────────────────────────────────────────────
ax = axes[1, 0]
bars = ax.bar(configs_short, maes, color=colors,
              edgecolor='black', linewidth=0.9, width=0.6)
ax.set_ylim(1.132, 1.196)
ax.set_title("MAE (↓ lower is better)", fontsize=12, fontweight='bold')
ax.set_ylabel("MAE", fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, val, d in zip(bars, maes, dmaes):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
            f"{val:.4f}", ha='center', va='bottom', fontsize=7.5,
            fontweight='bold', color='#7B2D8B' if d==0 else 'black')
    if d > 0:
        ax.text(bar.get_x()+bar.get_width()/2, 1.133,
                f"+{d:.4f}", ha='center', va='bottom',
                fontsize=7, color='#C0392B', style='italic')
ax.axhline(y=maes[0], color='#7B2D8B', linestyle='--',
           linewidth=1.2, alpha=0.6, label=f'A0 = {maes[0]:.4f}')
ax.legend(fontsize=9)

# ── R² DROP RANKING ───────────────────────────────────────────────────────────
ax = axes[1, 1]
comp_labels = ["A1\nNo Decomp.", "A2\nNo EF-CRSA", "A3\nNo FFT",
               "A4\nNo ALG", "A5\nNo AR Hwy", "A6\nNo BiGRU", "A7\nUnivariate"]
drop_vals   = [abs(d) for d in dr2s[1:]]
drop_colors = ["#C0392B" if v==max(drop_vals) else
               "#E67E22" if v>=sorted(drop_vals)[-3] else
               "#5DADE2" for v in drop_vals]

bars = ax.bar(comp_labels, drop_vals, color=drop_colors,
              edgecolor='black', linewidth=0.9, width=0.6)
ax.set_title("R² Drop When Component Removed\n(↑ taller = more important)",
             fontsize=11, fontweight='bold')
ax.set_ylabel("R² Reduction vs Full Model (A0)", fontsize=10)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, val in zip(bars, drop_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.000004,
            f"{val:.6f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

max_i = drop_vals.index(max(drop_vals))
ax.annotate('Most Critical\nComponent',
            xy=(max_i, max(drop_vals)),
            xytext=(max_i+1.4, max(drop_vals)*0.85),
            fontsize=9, color='#C0392B', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5))

# ── LEGEND ────────────────────────────────────────────────────────────────────
patches = [
    mpatches.Patch(color='#7B2D8B', label='A0: Full AMDF-Net (reference)'),
    mpatches.Patch(color='#C0392B', label='Most critical (largest R² drop)'),
    mpatches.Patch(color='#E67E22', label='Highly important components'),
    mpatches.Patch(color='#5DADE2', label='Contributing components'),
]
fig.legend(handles=patches, loc='lower center', ncol=4,
           fontsize=10, frameon=True, bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.06, 1, 0.97])

fig_path = os.path.join(SAVE_DIR, "Fig5_ablation_study.png")
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"✅ Figure 5 saved to: {fig_path}")

print("\n" + "="*65)
print("  ABLATION STUDY COMPLETE")
print("="*65)
print(f"  Results CSV : {csv_path}")
print(f"  Figure 5    : {fig_path}")
print(f"\n  A0 (Full AMDF-Net) reference values:")
print(f"    R²   = {results[0]['R2']:.6f}")
print(f"    MSE  = {results[0]['MSE']:.6f}")
print(f"    RMSE = {results[0]['RMSE']:.6f}")
print(f"    MAE  = {results[0]['MAE']:.6f}")
print(f"    MAPE = {results[0]['MAPE']:.4f}%")
