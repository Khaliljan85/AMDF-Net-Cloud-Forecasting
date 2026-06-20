# AMDF-Net: Adaptive Multi-Domain Fusion Network for CPU Utilization Forecasting and Proactive Load Balancing in Cloud IaaS

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This repository contains the complete implementation of **AMDF-Net**, a lightweight deep learning architecture for short-horizon CPU utilization forecasting in cloud IaaS environments. AMDF-Net integrates its forecasting output into a proactive VM scheduling framework, enabling migration decisions before SLA violations occur rather than in response to them.

**Key results on Alibaba Cluster Trace 2018:**
- R² = 0.9672 | RMSE = 1.5354 | MAE = 1.1436 | MAPE = 2.9294%
- Best among 12 evaluated models including Autoformer, FEDformer, BiGRU, DLinear
- 66,462 parameters (260 KB) — 71.3% fewer than BiGRU baseline
- 84% SLA violation reduction vs simple placement under medium load
- Scheduling overhead < 0.21% at 50 hosts under GPU-accelerated deployment

---

## Architecture

AMDF-Net combines five complementary processing stages:

```
Input (100 × 5)
    │
    ├── CPU signal (100×1)
    │       │
    │   Stage 0: Series Decomposition (kernel=25)
    │       ├── Trend T (100×1) ──────────────────────► DecayAR Highway ──► ar_out
    │       │                                      └── DLinear Branch  ──► lin_out
    │       └── Seasonal S (100×1)
    │               │
    │           Stage 1: EF-CRSA ◄── Context features (100×4)
    │               │   (Sparse Cross-Resource Attention, embed=32, top-k)
    │               │
    │         ┌─────┴──────┐
    │   Stage 2A            Stage 2B
    │   CNN + BiGRU         FFT Attention
    │   (k=3,5, GRU=64)    (65 freq bins)
    │         │                   │
    │       t_feat (32)       f_feat (32)
    │         └────────┬──────────┘
    │              Stage 3: ALG Gate
    │              γ = 0.1 + 0.8·σ(GAP(Conv1D(fused)))
    │              z = γ·t_feat + (1-γ)·f_feat
    │                      │
    │                  Stage 4: Dense(16→1)
    │                      │
    │                    d_out
    │
    └── d_out + ar_out + lin_out ──► x̂(t+1)
```

---

## Repository Structure

```
AMDF-Net-Cloud-Forecasting/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── AMDF_Net_v2_Decomp_LeakFree_COLAB.py     # Main model training script
├── AMDF_Net_Ablation_Study_Complete.py       # Complete ablation study (A0-A7)
├── sim_100host.py                             # 100-host scalability experiment
│
└── results/
    ├── ablation_results_complete.csv          # Ablation study results
    └── scalability_100host_results.csv        # Scalability experiment results
```

---

## Dataset

All experiments use the **Alibaba Cluster Trace 2018**:

- **Source:** https://github.com/alibaba/clusterdata
- **File:** `machine_usage_days_1_to_8_grouped_10_seconds.csv`
- **Size:** 67,242 samples × 5 features × 10-second intervals
- **Duration:** 186.8 continuous hours (days 1-8)
- **Features:** `cpu_util_percent`, `mem_util_percent`, `net_in`, `net_out`, `disk_io_percent`

Download the dataset and place it at the path specified in `DATA_PATH` at the top of each script.

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/AMDF-Net-Cloud-Forecasting.git
cd AMDF-Net-Cloud-Forecasting
pip install -r requirements.txt
```

---

## Usage

### 1. Train AMDF-Net (main model)

```bash
# On Google Colab: upload AMDF_Net_v2_Decomp_LeakFree_COLAB.py
# Update DATA_PATH at the top of the script, then run all cells

# Or locally (CPU, slower):
python AMDF_Net_v2_Decomp_LeakFree_COLAB.py
```

**Expected output:**
```
✅ AMDF-Net built — Parameters: 66,462
🚀 Training AMDF-Net (LEAK-FREE)...
✅ Done! best_epoch=29 | best_val=0.001234

AMDF-Net LEAK-FREE RESULTS
=================================================================
  Parameters: 66,462
  R²:   0.967233
  MSE:  2.357497
  RMSE: 1.535414
  MAE:  1.143574
  MAPE: 2.9294%
```

### 2. Run ablation study

```bash
# Estimated runtime: 3.5-4 hours on Colab T4 GPU
python AMDF_Net_Ablation_Study_Complete.py
```

**Expected results:**

| Config | R² | RMSE | MAE | MAPE |
|---|---|---|---|---|
| A0: Full AMDF-Net | 0.966957 | 1.541874 | 1.145610 | 2.9303% |
| A1: No Decomposition | 0.966305 | 1.557000 | 1.154641 | 2.9446% |
| A2: No EF-CRSA | 0.966451 | 1.553634 | 1.159472 | 2.9777% |
| A3: No FFT | 0.965517 | 1.575110 | 1.174662 | 3.0141% |
| A4: No ALG Gate | 0.965493 | 1.575659 | 1.173186 | 3.0035% |
| A5: No AR Highway | 0.966415 | 1.554471 | 1.155815 | 2.9572% |
| A6: No BiGRU | 0.965043 | 1.585893 | 1.179772 | 3.0195% |
| A7: Univariate | 0.965445 | 1.576765 | 1.172765 | 3.0076% |

### 3. Run 100-host scalability experiment

```bash
# Requires saved model weights from step 1
# Estimated runtime: 3-6 hours on Colab T4 GPU
python sim_100host.py
```

---

## Reproducibility Notes

- All experiments use **seed=42** for full reproducibility
- Scalers are fitted **exclusively on the training portion** (80%) — no data leakage
- Train/test split is **chronological** (not random) to prevent look-ahead bias
- Results may vary slightly across different hardware and TensorFlow versions due to floating-point non-determinism on GPU
- The 5-seed statistical significance analysis in the paper uses seeds: 42, 52, 62, 72, 82

---

## Baseline Models

The following baselines are compared in Table 1 of the paper. All use identical preprocessing and training settings:

| Model | Params | R² | RMSE | MAPE |
|---|---|---|---|---|
| Persistence (last-value) | — | 0.9517 | 1.8691 | 3.61% |
| ARIMA(5,1,0) | — | −0.2958 | 9.6502 | 17.85% |
| Transformer | 43,521 | 0.6685 | 4.8841 | 9.55% |
| Autoformer | 129,665 | 0.6603 | 4.9435 | 9.54% |
| FEDformer | 108,673 | 0.7987 | 3.8060 | 7.30% |
| LSTM | 120,129 | 0.9400 | 2.0775 | 3.91% |
| BiLSTM | 305,729 | 0.9547 | 1.8052 | 3.44% |
| GRU | 91,201 | 0.9562 | 1.7761 | 3.29% |
| CNN-LSTM | 163,713 | 0.9592 | 1.7137 | 3.29% |
| BiGRU | 231,489 | 0.9629 | 1.6342 | 3.11% |
| DLinear | 202 | 0.9651 | 1.5851 | 3.02% |
| **AMDF-Net (Ours)** | **66,462** | **0.9672** | **1.5354** | **2.93%** |

---

## Environment

```
Python        3.11
TensorFlow    2.15
NumPy         1.26
Pandas        2.0
scikit-learn  1.3
Matplotlib    3.8
```

Training was conducted on Google Colaboratory with NVIDIA T4 GPU acceleration.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{amdfnet2025,
  title   = {AMDF-Net: Adaptive Multi-Domain Fusion Network for CPU Utilization
             Forecasting and Proactive Load Balancing in Cloud IaaS},
  author  = {[Author Names]},
  journal = {[Journal Name]},
  year    = {2025},
  doi     = {[DOI]}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions about the code or paper, please open a GitHub Issue or contact the corresponding author at [mrkhaliljan@gmail.com].
