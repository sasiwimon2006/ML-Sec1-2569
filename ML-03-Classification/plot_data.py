from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from load_data import CLASS_NAMES


def save_class_distribution(y, out_path: str = "result_plot/class_distribution.png"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    values, counts = np.unique(y, return_counts=True)
    labels = [CLASS_NAMES.get(int(v), str(v)) for v in values]

    plt.figure(figsize=(9, 4.5))
    plt.bar(labels, counts)
    plt.title("ECG Heartbeat Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Samples")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_sample_waveforms(X, y, out_path: str = "result_plot/sample_waveforms.png"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    classes = sorted(np.unique(y))

    fig, axes = plt.subplots(len(classes), 1, figsize=(9, 2.2 * len(classes)), sharex=True)
    if len(classes) == 1:
        axes = [axes]

    for ax, c in zip(axes, classes):
        idx = np.where(y == c)[0][0]
        ax.plot(X[idx])
        ax.set_ylabel(CLASS_NAMES.get(int(c), str(c)), fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Step (0-186)")
    fig.suptitle("Sample ECG Heartbeat Waveforms by Class")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()