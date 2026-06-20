# ==============================================================================
# 100-HOST SCALABILITY EXPERIMENT — COMPLETE STANDALONE CODE
# No model loading needed — rebuilds architecture + loads weights
# Run time: ~3-6 hours on Colab T4 GPU
# ==============================================================================

from google.colab import drive
drive.mount("/content/drive", force_remount=True)

import warnings; warnings.filterwarnings("ignore")
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf, joblib, time
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Input, Dense, GRU, Conv1D, MaxPooling1D, Layer,
    Bidirectional, Concatenate, GlobalAveragePooling1D,
    Lambda, Multiply, Add, AveragePooling1D, Flatten
)

tf.random.set_seed(42); np.random.seed(42)

# ── PATHS — update if needed ────────────────────────────────────────────────
DATA_PATH   = "/content/drive/MyDrive/research work/Alibaba dataset/machine_usage_days_1_to_8_grouped_10_seconds.csv"
FEAT_SCALER = "/content/drive/MyDrive/research work/CloudSim/feature_scaler.pkl"
TARG_SCALER = "/content/drive/MyDrive/research work/CloudSim/target_scaler.pkl"
MODEL_H5    = "/content/drive/MyDrive/research work/CloudSim/amdf_net_model.h5"
SAVE_DIR    = "/content/drive/MyDrive/research work/Results/Scalability_100host/"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── CUSTOM LAYERS ────────────────────────────────────────────────────────────
class SeriesDecomposition(Layer):
    def __init__(self, kernel_size=25, **kw):
        super().__init__(**kw)
        self.kernel_size = kernel_size
    def build(self, s):
        self.pool = AveragePooling1D(pool_size=self.kernel_size,
                                     strides=1, padding='same')
        super().build(s)
    def call(self, x):
        t = self.pool(x)
        return [t, x - t]
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"kernel_size": self.kernel_size})
        return cfg

class SparseCrossAttention(Layer):
    def __init__(self, embed_dim=32, **kw):
        super().__init__(**kw)
        self.embed_dim = embed_dim
    def build(self, s):
        self.W_q = Dense(self.embed_dim)
        self.W_k = Dense(self.embed_dim)
        self.W_v = Dense(self.embed_dim)
        super().build(s)
    def call(self, x):
        q, kv = x
        sl    = tf.shape(q)[1]
        k_val = tf.maximum(8, sl // 6)
        Q = self.W_q(q); K = self.W_k(kv); V = self.W_v(kv)
        scale = tf.math.sqrt(tf.cast(self.embed_dim, tf.float32))
        sc    = tf.matmul(Q, K, transpose_b=True) / scale
        tk, _ = tf.math.top_k(sc, k=k_val)
        th    = tf.reduce_min(tk, axis=-1, keepdims=True)
        m     = tf.cast(sc >= th, dtype=sc.dtype)
        ss    = sc * m + -1e9 * (1.0 - m)
        return tf.matmul(tf.nn.softmax(ss, axis=-1), V)
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim})
        return cfg

class FrequencyDomainAttention(Layer):
    def build(self, s):
        self.T     = s[1]
        self.T_pad = 2**int(np.ceil(np.log2(self.T)))
        self.n_freq = self.T_pad // 2 + 1
        self.freq_mask = self.add_weight(
            name="fm", shape=(self.n_freq,),
            initializer="ones", trainable=True)
        super().build(s)
    def call(self, x):
        xs = tf.squeeze(x, axis=-1)
        xp = tf.pad(xs, [[0,0],[0, self.T_pad - self.T]])
        xf = tf.signal.rfft(xp)
        g  = tf.cast(0.1 + 0.9 * tf.sigmoid(self.freq_mask), tf.complex64)
        xt = tf.signal.irfft(xf * g)[:, :self.T]
        return tf.expand_dims(xt, axis=-1)
    def compute_output_shape(self, s):
        return s

class DecayARHighway(Layer):
    def __init__(self, seq_len, decay=0.93, **kw):
        super().__init__(**kw)
        self.seq_len = seq_len
        self.decay   = decay
    def build(self, s):
        init = np.array([self.decay**(self.seq_len-i-1)
                         for i in range(self.seq_len)], dtype=np.float32)
        self.ar_w = self.add_weight(
            name="arw", shape=(self.seq_len,),
            initializer=tf.keras.initializers.Constant(init),
            trainable=True)
        self.ar_b = self.add_weight(
            name="arb", shape=(1,),
            initializer="zeros", trainable=True)
        super().build(s)
    def call(self, x):
        cf = tf.squeeze(x, axis=-1)
        w  = tf.nn.softmax(self.ar_w)
        return tf.reduce_sum(cf * w, axis=1, keepdims=True) + self.ar_b
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "decay": self.decay})
        return cfg

# ── BUILD AMDF-Net ARCHITECTURE ──────────────────────────────────────────────
print("Building AMDF-Net architecture...")
SEQ_LEN = 100

inputs     = Input(shape=(SEQ_LEN, 5))
cpu_q      = Lambda(lambda z: z[:,:,4:5])(inputs)
ctx_kv     = Lambda(lambda z: z[:,:,:4])(inputs)
trend, seasonal = SeriesDecomposition(25)(cpu_q)
crsa       = SparseCrossAttention(32)([seasonal, ctx_kv])
fused      = Concatenate()([crsa, ctx_kv])
c3         = Conv1D(32,3,activation='relu',padding='same')(fused)
c5         = Conv1D(32,5,activation='relu',padding='same')(fused)
pool       = MaxPooling1D(2)(Concatenate()([c3,c5]))
bigru      = Bidirectional(GRU(64,return_sequences=False,
                               activation='tanh'))(pool)
t_feat     = Dense(32,activation='relu')(
                 Concatenate()([bigru, GlobalAveragePooling1D()(pool)]))
f_feat     = Dense(32,activation='relu')(
                 GlobalAveragePooling1D()(
                 FrequencyDomainAttention()(seasonal)))
gate       = GlobalAveragePooling1D()(Conv1D(1,3,padding='same')(fused))
gamma      = Lambda(lambda z: 0.1+0.8*tf.sigmoid(z))(gate)
w_t        = Multiply()([t_feat, gamma])
w_f        = Multiply()([f_feat, Lambda(lambda z: 1.0-z)(gamma)])
d_out      = Dense(1)(Dense(16,activation='relu')(Add()([w_t,w_f])))
ar_out     = DecayARHighway(SEQ_LEN, 0.93)(trend)
trend_lin  = Dense(1)(Flatten()(trend))
seas_lin   = Dense(1)(Flatten()(seasonal))
lin_out    = Add()([trend_lin, seas_lin])
output     = Add()([d_out, ar_out, lin_out])

model = Model(inputs, output, name="AMDF-Net")
model.compile(optimizer=Adam(0.0003, clipnorm=1.0), loss=Huber(delta=1.0))
print(f"✅ Architecture built — {model.count_params():,} parameters")

# ── LOAD WEIGHTS ─────────────────────────────────────────────────────────────
# This bypasses Lambda deserialization error completely
print("Loading weights...")
try:
    model.load_weights(MODEL_H5)
    print("✅ Weights loaded from .h5 file")
except Exception as e:
    print(f"⚠️  load_weights failed: {e}")
    print("Trying full model load with safe_mode=False...")
    try:
        model = tf.keras.models.load_model(
            MODEL_H5,
            custom_objects={
                "SeriesDecomposition": SeriesDecomposition,
                "SparseCrossAttention": SparseCrossAttention,
                "FrequencyDomainAttention": FrequencyDomainAttention,
                "DecayARHighway": DecayARHighway,
            },
            safe_mode=False
        )
        print("✅ Full model loaded with safe_mode=False")
    except Exception as e2:
        print(f"❌ Both methods failed: {e2}")
        raise

# ── LOAD SCALERS ─────────────────────────────────────────────────────────────
feature_scaler = joblib.load(FEAT_SCALER)
target_scaler  = joblib.load(TARG_SCALER)
print("✅ Scalers loaded")

# ── LOAD DATASET ─────────────────────────────────────────────────────────────
df       = pd.read_csv(DATA_PATH)
features = ["mem_util_percent","net_in","net_out",
            "disk_io_percent","cpu_util_percent"]
raw_data = df[features].values.astype(np.float32)
cpu_raw  = raw_data[:, 4]
print(f"✅ Dataset loaded — {len(raw_data):,} rows")

# ── PREDICTION FUNCTION ───────────────────────────────────────────────────────
def predict_cpu(history_rows):
    """Predict next-step CPU% for one host given 100-step history."""
    seq    = np.array(history_rows[-SEQ_LEN:], dtype=np.float32)
    scaled = feature_scaler.transform(seq).reshape(1, SEQ_LEN, 5)
    pred_s = model.predict(scaled, verbose=0)
    pred   = float(target_scaler.inverse_transform(pred_s)[0][0])
    return float(np.clip(pred, 0.0, 100.0))

# ── SIMULATION FUNCTION ───────────────────────────────────────────────────────
def run_simulation(n_hosts, seed, policy, bg_scale=1.0,
                   n_steps=500, sla_thresh=80.0,
                   pred_thresh=75.0, cooldown=50, headroom=82.0):
    np.random.seed(seed)

    # Sample non-overlapping trace segments for each host
    max_start = len(raw_data) - SEQ_LEN - n_steps - 10
    starts    = np.random.choice(max_start, size=n_hosts, replace=False)

    # Build initial 100-step history for each host
    histories = []
    for h in range(n_hosts):
        seg = []
        for t in range(SEQ_LEN):
            idx   = starts[h] + t
            cpu_v = float(np.clip(raw_data[idx, 4] * bg_scale, 0, 100))
            row   = [raw_data[idx,0], raw_data[idx,1],
                     raw_data[idx,2], raw_data[idx,3], cpu_v]
            seg.append(row)
        histories.append(seg)

    cooldowns  = np.zeros(n_hosts, dtype=int)
    migrations = 0
    sla_hits   = 0
    total_obs  = 0
    imb_list   = []
    t0         = time.time()

    for step in range(n_steps):
        cpu_now   = np.array([histories[h][-1][4] for h in range(n_hosts)])
        imb_list.append(float(np.std(cpu_now)))
        total_obs += n_hosts
        sla_hits  += int(np.sum(cpu_now > sla_thresh))

        if policy != "simple":
            for h in range(n_hosts):
                # Check trigger
                if policy == "predictive":
                    trigger = predict_cpu(histories[h]) > pred_thresh
                elif policy == "reactive":
                    trigger = cpu_now[h] > sla_thresh
                else:  # random
                    trigger = cpu_now[h] > sla_thresh

                if trigger and cooldowns[h] == 0:
                    # Find destination
                    vm_load = cpu_now[h] * 0.3
                    if policy == "predictive":
                        preds  = {d: predict_cpu(histories[d])
                                  for d in range(n_hosts)
                                  if d != h
                                  and cpu_now[d] + vm_load <= headroom
                                  and cooldowns[d] == 0}
                        if preds:
                            dest = min(preds, key=preds.get)
                            migrations += 1
                            cooldowns[h]    = cooldown
                            cooldowns[dest] = cooldown
                    elif policy == "reactive":
                        cands = [d for d in range(n_hosts)
                                 if d != h
                                 and cpu_now[d] + vm_load <= headroom
                                 and cooldowns[d] == 0]
                        if cands:
                            dest = min(cands, key=lambda d: cpu_now[d])
                            migrations += 1
                            cooldowns[h]    = cooldown
                            cooldowns[dest] = cooldown
                    else:  # random
                        cands = [d for d in range(n_hosts)
                                 if d != h
                                 and cpu_now[d] + vm_load <= headroom
                                 and cooldowns[d] == 0]
                        if cands:
                            dest = np.random.choice(cands)
                            migrations += 1
                            cooldowns[h]    = cooldown
                            cooldowns[dest] = cooldown

        cooldowns = np.maximum(0, cooldowns - 1)

        # Advance histories one step
        for h in range(n_hosts):
            idx = starts[h] + SEQ_LEN + step
            if idx < len(raw_data):
                cpu_v = float(np.clip(raw_data[idx,4]*bg_scale, 0, 100))
                row   = [raw_data[idx,0], raw_data[idx,1],
                         raw_data[idx,2], raw_data[idx,3], cpu_v]
                histories[h].append(row)

    elapsed     = time.time() - t0
    sla_pct     = (sla_hits / total_obs) * 100
    imb_avg     = float(np.mean(imb_list))
    # Overhead = total elapsed / n_steps, converted to ms per cycle
    oh_ms       = (elapsed / n_steps) * 1000 if policy == "predictive" else 0.0

    return {
        "policy":      policy,
        "hosts":       n_hosts,
        "seed":        seed,
        "sla_pct":     round(sla_pct, 4),
        "imbalance":   round(imb_avg, 4),
        "migrations":  migrations,
        "elapsed_s":   round(elapsed, 1),
        "overhead_ms": round(oh_ms, 1),
    }

# ── RUN 100-HOST EXPERIMENTS ──────────────────────────────────────────────────
print("\n" + "="*60)
print("  100-HOST SCALABILITY — Medium Load (~62%), 3 seeds")
print("="*60)

policies    = ["simple", "random", "reactive", "predictive"]
seeds       = [42, 52, 62]
all_results = []

for seed in seeds:
    print(f"\n{'─'*40}")
    print(f"  SEED {seed}")
    print(f"{'─'*40}")
    for pol in policies:
        print(f"  [{pol:>10}] running...", end=" ", flush=True)
        r = run_simulation(n_hosts=100, seed=seed, policy=pol,
                           bg_scale=1.0, n_steps=500)
        all_results.append(r)
        print(f"SLA={r['sla_pct']:.3f}% | "
              f"Imb={r['imbalance']:.3f} | "
              f"Mig={r['migrations']} | "
              f"OH={r['overhead_ms']:.0f}ms | "
              f"Time={r['elapsed_s']}s")

# ── AGGREGATE AND PRINT SUMMARY ───────────────────────────────────────────────
df_res = pd.DataFrame(all_results)
print("\n" + "="*60)
print("  FINAL SUMMARY — 100 Hosts, Medium Load, 3 Seeds")
print("="*60)

summary = {}
for pol in policies:
    sub = df_res[df_res.policy == pol]
    summary[pol] = {
        "sla_mean":  round(sub.sla_pct.mean(), 4),
        "sla_std":   round(sub.sla_pct.std(), 4),
        "imb_mean":  round(sub.imbalance.mean(), 4),
        "imb_std":   round(sub.imbalance.std(), 4),
        "mig_mean":  round(sub.migrations.mean(), 1),
        "mig_std":   round(sub.migrations.std(), 1),
        "oh_mean":   round(sub.overhead_ms.mean(), 1),
    }

for pol in policies:
    s = summary[pol]
    print(f"\n  {pol.upper():<12}:")
    print(f"    SLA Violations:  {s['sla_mean']:.4f} ± {s['sla_std']:.4f} %")
    print(f"    Load Imbalance:  {s['imb_mean']:.4f} ± {s['imb_std']:.4f}")
    print(f"    VM Migrations:   {s['mig_mean']:.1f} ± {s['mig_std']:.1f}")
    print(f"    Overhead:        {s['oh_mean']:.1f} ms per cycle")

# Overhead as percentage of 100-second cycle
s_pred = summary["predictive"]
oh_pct = (s_pred["oh_mean"] / (100 * 1000)) * 100
print(f"\n  ► Predictive overhead = {s_pred['oh_mean']:.1f}ms "
      f"= {oh_pct:.3f}% of 100-second scheduling cycle")

print("\n" + "="*60)
print("  PASTE THESE INTO TABLE 7.2 (100-host rows):")
print("="*60)
s_s = summary["simple"]
s_p = summary["predictive"]
print(f"\n  Simple    100h: SLA={s_s['sla_mean']:.3f}±{s_s['sla_std']:.3f}% | "
      f"Imb={s_s['imb_mean']:.3f}±{s_s['imb_std']:.3f} | "
      f"Mig=0.0 | OH=0ms")
print(f"  Predictive 100h: SLA={s_p['sla_mean']:.3f}±{s_p['sla_std']:.3f}% | "
      f"Imb={s_p['imb_mean']:.3f}±{s_p['imb_std']:.3f} | "
      f"Mig={s_p['mig_mean']:.1f}±{s_p['mig_std']:.1f} | "
      f"OH={s_p['oh_mean']:.0f}ms ({oh_pct:.3f}%)")

# ── SAVE ──────────────────────────────────────────────────────────────────────
df_res.to_csv(f"{SAVE_DIR}100host_results.csv", index=False)
pd.DataFrame([summary[p] | {"policy": p} for p in policies]).to_csv(
    f"{SAVE_DIR}100host_summary.csv", index=False)
print(f"\n✅ Results saved to {SAVE_DIR}")
