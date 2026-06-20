
#   AMDF-Net's cross-resource attention, frequency analysis, and gating.
# Architecture:
#   Stage 0 (NEW): Series Decomposition of CPU -> trend + seasonal
#   Stage 1: EF-CRSA (cross-resource sparse attention) on [trend,seasonal,ctx]
#   Stage 2A: Multi-scale CNN + BiGRU
#   Stage 2B: FFT frequency-domain attention (on seasonal component)
#   Stage 3: ALG Gate (adaptive fusion)
#   Stage 4: Deep forecast
#   Stage 5: DecayAR Highway (on trend component) + DLinear-style linear branch
#
# Settings: lr=0.0003, clipnorm=1.0, batch=32, epochs=60, seq=100, leak-free
# ==============================================================================
MODEL_NAME = "AMDF-Net"

from google.colab import drive
drive.mount("/content/drive", force_remount=True)

import warnings; warnings.filterwarnings("ignore")
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import Huber

tf.keras.backend.clear_session()
tf.random.set_seed(42); np.random.seed(42)

# ===== LEAK-FREE PREPROCESSING =====
file_name = "/content/drive/MyDrive/machine_usage_days_1_to_8_grouped_10_seconds.csv"
df       = pd.read_csv(file_name)
features = ["mem_util_percent","net_in","net_out","disk_io_percent","cpu_util_percent"]
data     = df[features].values.astype(np.float32)
target_col_index = 4
seq_length = 100

# THE LEAK-FREE FIX
n_raw     = len(data)
train_raw = int(n_raw * 0.80)
print(f"Raw: {n_raw} rows | Train portion: {train_raw} (80%) | Test: {n_raw-train_raw} (20%)")

feature_scaler = MinMaxScaler(feature_range=(0,1))
feature_scaler.fit(data[:train_raw])             # train only
target_scaler  = MinMaxScaler(feature_range=(0,1))
target_scaler.fit(data[:train_raw, target_col_index].reshape(-1,1))
print(f"✅ Scaler fitted on TRAIN ONLY ({train_raw} rows) — NO LEAKAGE")

scaled_data = feature_scaler.transform(data)     # apply train stats to full series
X,y = [],[]
for i in range(len(scaled_data) - seq_length):
    X.append(scaled_data[i:i+seq_length,:])
    y.append(scaled_data[i+seq_length, target_col_index])
X,y = np.array(X,dtype=np.float32), np.array(y,dtype=np.float32)
split = int(len(X)*0.80)
X_train,y_train = X[:split], y[:split]
X_test, y_test  = X[split:], y[split:]
print(f"✅ Sequences — train={X_train.shape}, test={X_test.shape}")

# ===== CUSTOM LAYERS =====
from tensorflow.keras.layers import (Input, Dense, GRU, Conv1D, MaxPooling1D,
                                     Layer, Bidirectional, Concatenate,
                                     GlobalAveragePooling1D, Lambda,
                                     Multiply, Add, AveragePooling1D, Flatten)

class SeriesDecomposition(Layer):
    """DLinear-style decomposition: splits signal into trend + seasonal.
       trend = moving average (kernel_size), seasonal = input - trend."""
    def __init__(self, kernel_size=25, **kw):
        super().__init__(**kw); self.kernel_size = kernel_size
    def build(self, s):
        self.pool = AveragePooling1D(pool_size=self.kernel_size,
                                     strides=1, padding='same')
        super().build(s)
    def call(self, x):
        trend = self.pool(x)
        seasonal = x - trend
        return [trend, seasonal]
    def compute_output_shape(self, s):
        return [s, s]
    def get_config(self):
        cfg = super().get_config(); cfg.update({"kernel_size": self.kernel_size})
        return cfg

class SparseCrossAttention(Layer):
    def __init__(self, embed_dim=32, **kw):
        super().__init__(**kw); self.embed_dim = embed_dim
    def build(self, s):
        self.W_q = Dense(self.embed_dim); self.W_k = Dense(self.embed_dim)
        self.W_v = Dense(self.embed_dim); super().build(s)
    def call(self, x):
        q, kv = x
        sl = tf.shape(q)[1]; k_val = tf.maximum(8, sl // 6)
        Q, K, V = self.W_q(q), self.W_k(kv), self.W_v(kv)
        scale = tf.math.sqrt(tf.cast(self.embed_dim, tf.float32))
        sc = tf.matmul(Q, K, transpose_b=True) / scale
        tk, _ = tf.math.top_k(sc, k=k_val)
        th = tf.reduce_min(tk, axis=-1, keepdims=True)
        m  = tf.cast(sc >= th, dtype=sc.dtype)
        ss = sc * m + -1e9 * (1.0 - m)
        return tf.matmul(tf.nn.softmax(ss, axis=-1), V)
    def compute_output_shape(self, s):
        return (s[0][0], s[0][1], self.embed_dim)

class FrequencyDomainAttention(Layer):
    def build(self, s):
        self.T = s[1]; self.T_pad = 2**int(np.ceil(np.log2(self.T)))
        self.n_freq = self.T_pad // 2 + 1
        self.freq_mask = self.add_weight(
            name="fm", shape=(self.n_freq,), initializer="ones", trainable=True)
        super().build(s)
    def call(self, x):
        xs = tf.squeeze(x, axis=-1)
        xp = tf.pad(xs, [[0,0],[0, self.T_pad - self.T]])
        xf = tf.signal.rfft(xp)
        g  = tf.cast(0.1 + 0.9 * tf.sigmoid(self.freq_mask), tf.complex64)
        xt = tf.signal.irfft(xf * g)[:, :self.T]
        return tf.expand_dims(xt, axis=-1)
    def compute_output_shape(self, s): return s

class DecayARHighway(Layer):
    def __init__(self, seq_len, decay=0.93, **kw):
        super().__init__(**kw); self.seq_len = seq_len; self.decay = decay
    def build(self, s):
        init = np.array([self.decay**(self.seq_len-i-1)
                         for i in range(self.seq_len)], dtype=np.float32)
        self.ar_w = self.add_weight(
            name="arw", shape=(self.seq_len,),
            initializer=tf.keras.initializers.Constant(init), trainable=True)
        self.ar_b = self.add_weight(
            name="arb", shape=(1,), initializer="zeros", trainable=True)
        super().build(s)
    def call(self, x):
        cf = tf.squeeze(x, axis=-1)
        w  = tf.nn.softmax(self.ar_w)
        return tf.reduce_sum(cf * w, axis=1, keepdims=True) + self.ar_b
    def compute_output_shape(self, s): return (s[0], 1)


# ===== AMDF-Net MODEL =====
inputs = Input(shape=(seq_length, len(features)))
cpu_q  = Lambda(lambda z: z[:,:,4:5])(inputs)   # CPU channel
ctx_kv = Lambda(lambda z: z[:,:,:4])(inputs)    # mem/net/disk context

# ─── Stage 0 (NEW): Series Decomposition of CPU ────────────────────────────
trend, seasonal = SeriesDecomposition(kernel_size=25)(cpu_q)

# ─── Stage 1: EF-CRSA — now query = seasonal (the dynamic part) ─────────────
crsa   = SparseCrossAttention(32)([seasonal, ctx_kv])
fused  = Concatenate()([crsa, ctx_kv])

# ─── Stage 2A: Multi-scale CNN + BiGRU (on fused) ──────────────────────────
c3   = Conv1D(32,3,activation='relu',padding='same')(fused)
c5   = Conv1D(32,5,activation='relu',padding='same')(fused)
pool = MaxPooling1D(2)(Concatenate()([c3,c5]))
bigru= Bidirectional(GRU(64,return_sequences=False,activation='tanh'))(pool)
t_feat = Dense(32,activation='relu')(Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))

# ─── Stage 2B: FFT on the SEASONAL component (periodic patterns) ────────────
f_feat = Dense(32,activation='relu')(GlobalAveragePooling1D()(FrequencyDomainAttention()(seasonal)))

# ─── Stage 3: ALG Gate ──────────────────────────────────────────────────────
gate = GlobalAveragePooling1D()(Conv1D(1,3,padding='same')(fused))
gamma= Lambda(lambda z: 0.1+0.8*tf.sigmoid(z))(gate)
w_t  = Multiply()([t_feat, gamma])
w_f  = Multiply()([f_feat, Lambda(lambda z: 1.0-z)(gamma)])

# ─── Stage 4: Deep forecast ─────────────────────────────────────────────────
d_out = Dense(1)(Dense(16,activation='relu')(Add()([w_t,w_f])))

# ─── Stage 5a: DecayAR Highway on TREND (smooth, slow-moving part) ──────────
ar_out = DecayARHighway(seq_length,0.93)(trend)

# ─── Stage 5b (NEW): DLinear-style linear branch on trend + seasonal ────────
trend_lin    = Dense(1)(Flatten()(trend))      # 100->1 linear
seasonal_lin = Dense(1)(Flatten()(seasonal))   # 100->1 linear
lin_out      = Add()([trend_lin, seasonal_lin])

# ─── Final fusion: deep forecast + AR highway + linear decomposition ────────
output = Add()([d_out, ar_out, lin_out])
model  = Model(inputs=inputs, outputs=output)

model.compile(optimizer=Adam(learning_rate=0.0003, clipnorm=1.0),
              loss=Huber(delta=1.0))
n_params = model.count_params()
print("")
print(f"✅ {MODEL_NAME} built — Parameters: {n_params:,}")
model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=10,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=8, min_lr=1e-5, verbose=1)
]
print("")
print(f"🚀 Training {MODEL_NAME} (LEAK-FREE)...")
history = model.fit(X_train, y_train, epochs=60, batch_size=32,
                    validation_split=0.15, callbacks=callbacks, verbose=1)

best_val   = min(history.history["val_loss"])
best_epoch = history.history["val_loss"].index(best_val) + 1
stopped    = len(history.history["loss"])
print("")
print(f"✅ Done! best_epoch={best_epoch} | stopped_at={stopped} | best_val={best_val:.6f}")

# EVALUATE — ALL 5 METRICS (R², MSE, RMSE, MAE, MAPE)
pred_s   = model.predict(X_test, verbose=0)
pred_cpu = target_scaler.inverse_transform(pred_s)
act_cpu  = target_scaler.inverse_transform(y_test.reshape(-1,1))
r2   = r2_score(act_cpu, pred_cpu)
mse  = mean_squared_error(act_cpu, pred_cpu)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(act_cpu, pred_cpu)
mape = np.mean(np.abs((act_cpu - pred_cpu) / (act_cpu + 1e-10))) * 100

print("")
print("="*65)
print(f"  {MODEL_NAME} LEAK-FREE RESULTS")
print("="*65)
print(f"  Parameters: {n_params:,}")
print(f"  R²:   {r2:.6f}")
print(f"  MSE:  {mse:.6f}")
print(f"  RMSE: {rmse:.6f}")
print(f"  MAE:  {mae:.6f}")
print(f"  MAPE: {mape:.4f}%")
print(f"  Best epoch: {best_epoch}/{stopped}")
print("="*65)

# SAVE — all 5 metrics + params in CSV
save_dir = "/content/drive/MyDrive/research work/Results/LeakFree/"
os.makedirs(save_dir, exist_ok=True)
fname = MODEL_NAME.replace("-","_").lower()
pd.DataFrame([{
    "Model": MODEL_NAME, "Params": n_params,
    "R2": round(r2,6), "MSE": round(mse,6),
    "RMSE": round(rmse,6), "MAE": round(mae,6),
    "MAPE": round(mape,4),
    "best_epoch": best_epoch, "stopped_at": stopped,
    "best_val": round(best_val,6),
    "lr": 0.0003, "scaling": "leak-free"
}]).to_csv(f"{save_dir}{fname}_leakfree.csv", index=False)

# PLOT — Publication quality, all 5 metrics
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    f"AMDF-Net (Leak-Free, Alibaba Cluster Trace 2018)\n"
    f"Params={n_params:,} | R²={r2:.4f} | MSE={mse:.4f} | "
    f"RMSE={rmse:.4f} | MAE={mae:.4f} | MAPE={mape:.2f}%",
    fontsize=11, fontweight='bold', y=1.02
)

# Left: Loss curves
axes[0].plot(history.history["loss"], lw=2, label="Train Loss", color="#2196F3")
axes[0].plot(history.history["val_loss"], lw=2, ls="--", label="Val Loss", color="#F44336")
axes[0].set_title("Training & Validation Loss (Huber)", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=10); axes[0].grid(alpha=0.3)
axes[0].annotate(f"Best epoch: {best_epoch}\nBest val: {best_val:.6f}",
                 xy=(best_epoch, best_val),
                 xytext=(best_epoch + 2, best_val + 0.0002),
                 fontsize=9, color='red',
                 arrowprops=dict(arrowstyle='->', color='red'))

# Right: Actual vs Predicted with metrics box
n_s = min(300, len(act_cpu))
axes[1].plot(act_cpu[:n_s], lw=1.5, label="Actual", color="black")
axes[1].plot(pred_cpu[:n_s], lw=1.5, ls="--", label="Predicted", color="#9C27B0")
axes[1].set_title("Actual vs Predicted CPU Utilization (%)", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Time step (10s each)"); axes[1].set_ylabel("CPU Utilization (%)")
axes[1].legend(fontsize=10); axes[1].grid(alpha=0.3)

# Metrics text box inside right plot
metrics_text = (
    f"R²   = {r2:.6f}\n"
    f"MSE  = {mse:.6f}\n"
    f"RMSE = {rmse:.6f}\n"
    f"MAE  = {mae:.6f}\n"
    f"MAPE = {mape:.4f}%"
)
axes[1].text(0.02, 0.97, metrics_text,
             transform=axes[1].transAxes,
             fontsize=9.5, verticalalignment='top',
             fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5',
                       facecolor='lightyellow',
                       edgecolor='orange',
                       alpha=0.9))

plt.tight_layout()
plt.savefig(f"{save_dir}{fname}_leakfree_plot.png", dpi=300, bbox_inches="tight")
plt.show()
from google.colab import files
files.download(f"{save_dir}{fname}_leakfree_plot.png")
print(f"\n✅ Saved to {save_dir}")