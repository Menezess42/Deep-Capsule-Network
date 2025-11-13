import os
import json
import math
from datetime import datetime
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

# -----------------------
# EDITAR AQUI: caminhos para os JSONL gerados (um por experimento)
# -----------------------
CAPS_LOG_PATH = "./runs/capsnet_mnist_2025-11-07_15-37-02/metrics.jsonl"
CNN_LOG_PATH  = "./runs/cnn_mnist_2025-11-07_16-31-07/metrics.jsonl"

# pasta de saída
TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OUT_DIR = f"./analysis_plots_{TIMESTAMP}"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# Utilitários
# -----------------------
def load_jsonl(path):
    """Carrega um arquivo JSON Lines e retorna lista de dicts."""
    entries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except Exception:
                # ignora linhas malformadas
                continue
    return entries

def aggregate_epoch_metrics(entries):
    """
    Recebe lista de entries e retorna:
    - train_epoch_stats: dict(epoch -> {'loss_mean':..., 'acc_mean':..., 'batch_times': [...] , 'count':...})
    - val_epoch_stats: dict(epoch -> {'loss':..., 'acc':...})
    Observa: assume keys: type (train/val), epoch, batch (opt), loss, acc, batch_time (opt)
    """
    train_epoch = defaultdict(lambda: {"loss_sum":0.0, "acc_sum":0.0, "count":0, "batch_times":[]})
    val_epoch = defaultdict(lambda: {"loss_sum":0.0, "acc_sum":0.0, "count":0})

    for e in entries:
        t = e.get("type")
        epoch = e.get("epoch")
        if epoch is None:
            continue
        if t == "train":
            loss = float(e.get("loss", math.nan)) if e.get("loss", None) is not None else math.nan
            acc  = float(e.get("acc", math.nan))  if e.get("acc", None) is not None  else math.nan
            bt   = e.get("batch_time", None)
            train_epoch[epoch]["loss_sum"] += 0.0 if math.isnan(loss) else loss
            train_epoch[epoch]["acc_sum"]  += 0.0 if math.isnan(acc) else acc
            train_epoch[epoch]["count"]    += 0 if math.isnan(loss) or math.isnan(acc) else 1
            if bt is not None:
                try:
                    train_epoch[epoch]["batch_times"].append(float(bt))
                except Exception:
                    pass
        elif t == "val":
            loss = float(e.get("loss", math.nan)) if e.get("loss", None) is not None else math.nan
            acc  = float(e.get("acc", math.nan))  if e.get("acc", None) is not None  else math.nan
            val_epoch[epoch]["loss_sum"] += 0.0 if math.isnan(loss) else loss
            val_epoch[epoch]["acc_sum"]  += 0.0 if math.isnan(acc) else acc
            val_epoch[epoch]["count"]    += 0 if math.isnan(loss) or math.isnan(acc) else 1

    # compute means
    train_stats = {}
    for ep in sorted(train_epoch.keys()):
        info = train_epoch[ep]
        cnt = info["count"] if info["count"]>0 else 1
        train_stats[ep] = {
            "loss_mean": info["loss_sum"]/cnt if cnt else float("nan"),
            "acc_mean":  info["acc_sum"]/cnt if cnt else float("nan"),
            "batch_times": info["batch_times"],
            "count": info["count"]
        }

    val_stats = {}
    for ep in sorted(val_epoch.keys()):
        info = val_epoch[ep]
        cnt = info["count"] if info["count"]>0 else 1
        val_stats[ep] = {
            "loss": info["loss_sum"]/cnt if cnt else float("nan"),
            "acc":  info["acc_sum"]/cnt if cnt else float("nan"),
            "count": info["count"]
        }

    return train_stats, val_stats

def epoch_series_from_stats(stats, key):
    """Dado train_stats dict(epoch->{...}), retorna lists (epochs, values) ordenadas por epoch para a key."""
    epochs = sorted(stats.keys())
    vals = [stats[e].get(key, float("nan")) for e in epochs]
    return epochs, vals

# -----------------------
# Carrega dados
# -----------------------
caps_entries = load_jsonl(CAPS_LOG_PATH)
cnn_entries  = load_jsonl(CNN_LOG_PATH)

if not caps_entries:
    raise SystemExit(f"No entries found in CAPS log: {CAPS_LOG_PATH}")
if not cnn_entries:
    raise SystemExit(f"No entries found in CNN log: {CNN_LOG_PATH}")

caps_train_stats, caps_val_stats = aggregate_epoch_metrics(caps_entries)
cnn_train_stats,  cnn_val_stats  = aggregate_epoch_metrics(cnn_entries)

# epochs union (para plot alinhado)
epochs_caps = sorted(list(caps_train_stats.keys()))
epochs_cnn  = sorted(list(cnn_train_stats.keys()))
epochs_all = sorted(list(set(epochs_caps) | set(epochs_cnn)))

# -----------------------
# 1) Train Loss vs Epochs (Caps vs CNN)
# -----------------------
plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(figsize=(8,5))
e_caps, caps_train_loss = epoch_series_from_stats(caps_train_stats, "loss_mean")
e_cnn,  cnn_train_loss  = epoch_series_from_stats(cnn_train_stats, "loss_mean")

ax.plot(e_caps, caps_train_loss, marker='o', linestyle='-', label='CapsNet - Train Loss')
ax.plot(e_cnn,  cnn_train_loss,  marker='s', linestyle='--', label='CNN - Train Loss')
ax.set_xlabel("Epoch")
ax.set_ylabel("Train Loss")
ax.set_title("Train Loss per Epoch — CapsNet vs CNN")
ax.grid(True, linestyle=':', linewidth=0.5)
ax.legend()
plt.tight_layout()
outp = os.path.join(OUT_DIR, "train_loss_vs_epoch.png")
fig.savefig(outp, dpi=300)
plt.close(fig)

# -----------------------
# 2) Val Loss vs Epochs (Caps vs CNN)
# -----------------------
fig, ax = plt.subplots(figsize=(8,5))
e_caps_val, caps_val_loss = epoch_series_from_stats(caps_val_stats, "loss")
e_cnn_val,  cnn_val_loss  = epoch_series_from_stats(cnn_val_stats, "loss")

ax.plot(e_caps_val, caps_val_loss, marker='o', linestyle='-', label='CapsNet - Val Loss')
ax.plot(e_cnn_val,  cnn_val_loss,  marker='s', linestyle='--', label='CNN - Val Loss')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Loss")
ax.set_title("Validation Loss per Epoch — CapsNet vs CNN")
ax.grid(True, linestyle=':', linewidth=0.5)
ax.legend()
plt.tight_layout()
outp = os.path.join(OUT_DIR, "val_loss_vs_epoch.png")
fig.savefig(outp, dpi=300)
plt.close(fig)

# -----------------------
# 3) Train Accuracy vs Epochs (Caps vs CNN)
# -----------------------
fig, ax = plt.subplots(figsize=(8,5))
e_caps_acc, caps_train_acc = epoch_series_from_stats(caps_train_stats, "acc_mean")
e_cnn_acc,  cnn_train_acc  = epoch_series_from_stats(cnn_train_stats, "acc_mean")

ax.plot(e_caps_acc, caps_train_acc, marker='o', linestyle='-', label='CapsNet - Train Acc')
ax.plot(e_cnn_acc,  cnn_train_acc,  marker='s', linestyle='--', label='CNN - Train Acc')
ax.set_xlabel("Epoch")
ax.set_ylabel("Train Accuracy")
ax.set_title("Train Accuracy per Epoch — CapsNet vs CNN")
ax.grid(True, linestyle=':', linewidth=0.5)
ax.legend()
plt.tight_layout()
outp = os.path.join(OUT_DIR, "train_acc_vs_epoch.png")
fig.savefig(outp, dpi=300)
plt.close(fig)

# -----------------------
# 4) Val Accuracy vs Epochs (Caps vs CNN)
# -----------------------
fig, ax = plt.subplots(figsize=(8,5))
e_caps_vacc, caps_val_acc = epoch_series_from_stats(caps_val_stats, "acc")
e_cnn_vacc,  cnn_val_acc  = epoch_series_from_stats(cnn_val_stats, "acc")

ax.plot(e_caps_vacc, caps_val_acc, marker='o', linestyle='-', label='CapsNet - Val Acc')
ax.plot(e_cnn_vacc,  cnn_val_acc,  marker='s', linestyle='--', label='CNN - Val Acc')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.set_title("Validation Accuracy per Epoch — CapsNet vs CNN")
ax.grid(True, linestyle=':', linewidth=0.5)
ax.legend()
plt.tight_layout()
outp = os.path.join(OUT_DIR, "val_acc_vs_epoch.png")
fig.savefig(outp, dpi=300)
plt.close(fig)

# -----------------------
# 5) Batch time comparison: boxplot + mean per epoch lineplot (combined figure)
# -----------------------
# Collect all batch times per model
caps_all_times = []
for st in caps_train_stats.values():
    caps_all_times.extend(st.get("batch_times", []))
cnn_all_times = []
for st in cnn_train_stats.values():
    cnn_all_times.extend(st.get("batch_times", []))

# mean per epoch series
caps_epochs, caps_mean_times = [], []
for ep in sorted(caps_train_stats.keys()):
    times = caps_train_stats[ep].get("batch_times", [])
    caps_epochs.append(ep)
    caps_mean_times.append(np.mean(times) if times else float("nan"))

cnn_epochs, cnn_mean_times = [], []
for ep in sorted(cnn_train_stats.keys()):
    times = cnn_train_stats[ep].get("batch_times", [])
    cnn_epochs.append(ep)
    cnn_mean_times.append(np.mean(times) if times else float("nan"))

fig, (ax_box, ax_line) = plt.subplots(ncols=2, figsize=(12,5), gridspec_kw={'width_ratios':[1,1]})
# boxplot
ax_box.boxplot([caps_all_times, cnn_all_times], labels=["CapsNet", "CNN"], showfliers=False)
ax_box.set_ylabel("Batch Time (s)")
ax_box.set_title("Batch Time Distribution — CapsNet vs CNN")
ax_box.grid(True, linestyle=':', linewidth=0.4)

# mean per epoch lineplot
ax_line.plot(caps_epochs, caps_mean_times, marker='o', linestyle='-', label='CapsNet mean batch_time')
ax_line.plot(cnn_epochs,  cnn_mean_times,  marker='s', linestyle='--', label='CNN mean batch_time')
ax_line.set_xlabel("Epoch")
ax_line.set_ylabel("Mean Batch Time (s)")
ax_line.set_title("Mean Batch Time per Epoch")
ax_line.grid(True, linestyle=':', linewidth=0.4)
ax_line.legend()

plt.tight_layout()
outp = os.path.join(OUT_DIR, "batch_time_comparison.png")
fig.savefig(outp, dpi=300)
plt.close(fig)

# -----------------------
# Resumo de saída
# -----------------------
print("Plots gerados em:", OUT_DIR)
print("  - train_loss_vs_epoch.png")
print("  - val_loss_vs_epoch.png")
print("  - train_acc_vs_epoch.png")
print("  - val_acc_vs_epoch.png")
print("  - batch_time_comparison.png")
