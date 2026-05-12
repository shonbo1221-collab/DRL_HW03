from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def moving_average(series, window=20):
    return pd.Series(series).rolling(window=window, min_periods=1).mean()


def plot_metric(csv_path, metric, output_path, title, window=20):
    df = pd.read_csv(csv_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(df["episode"], df[metric], alpha=0.35, label=metric)
    plt.plot(df["episode"], moving_average(df[metric], window), label=f"{metric} MA({window})")
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(metric)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_comparison(csv_paths, labels, metric, output_path, title, window=20):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    for csv_path, label in zip(csv_paths, labels):
        df = pd.read_csv(csv_path)
        plt.plot(df["episode"], moving_average(df[metric], window), label=label)
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(metric)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
