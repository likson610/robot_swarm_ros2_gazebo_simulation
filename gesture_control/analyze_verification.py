#!/usr/bin/env python3
import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


def load_log(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "timestamp": float(row["timestamp"]),
                "topic": row["topic"],
                "payload": row["payload"],
                "expected": row["expected"],
                "verdict": row["verdict"],
                "t_proc_ms": float(row["t_proc_ms"]),
                "t_confirm_ms": float(row["t_confirm_ms"]),
                "t_seq_ms": float(row["t_seq_ms"]),
                "jitter_drops": int(row["jitter_drops"]),
                "buffer_corrections": int(row["buffer_corrections"]),
            })
    return rows


def summarize_array(values):
    if not values:
        return None
    arr = np.array(values, dtype=float)
    return {
        "n": len(arr),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def print_report(rows):
    bench_rows = [r for r in rows if r["verdict"] in ("TP", "FP_WRONG", "FN_TIMEOUT")]
    valid_pub = [r for r in rows if r["verdict"] != "FN_TIMEOUT"]

    print("=" * 60)
    print("RAPORT WERYFIKACJI SYSTEMU STEROWANIA GESTAMI")
    print("=" * 60)
    print(f"Laczna liczba rekordow w logu: {len(rows)}")

    if bench_rows:
        tp = sum(1 for r in bench_rows if r["verdict"] == "TP")
        fp = sum(1 for r in bench_rows if r["verdict"] == "FP_WRONG")
        fn = sum(1 for r in bench_rows if r["verdict"] == "FN_TIMEOUT")
        total = tp + fp + fn
        acc = (tp / total * 100.0) if total else 0.0
        precision = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
        recall = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
        print(f"\n[TRYB TESTOWY - SKUTECZNOSC]")
        print(f"  Proby: {total} | TP={tp} | FP={fp} | FN={fn}")
        print(f"  Skutecznosc (Accuracy): {acc:.2f}%")
        print(f"  Precyzja (Precision):   {precision:.2f}%")
        print(f"  Czulosc (Recall):       {recall:.2f}%")

    for label, key in [
        ("T_proc (przetwarzanie klatki -> ROS 2)", "t_proc_ms"),
        ("T_confirm (zatwierdzenie piescia -> ROS 2)", "t_confirm_ms"),
        ("T_seq (pokazanie gestu -> ROS 2)", "t_seq_ms"),
    ]:
        vals = [r[key] for r in valid_pub if r[key] > 0]
        stats = summarize_array(vals)
        if stats:
            print(f"\n[{label}] (n={stats['n']})")
            print(
                f"  Sr: {stats['mean']:.1f} ms | Mediana: {stats['median']:.1f} ms | "
                f"SD: {stats['std']:.1f} ms | Min: {stats['min']:.1f} ms | "
                f"P95: {stats['p95']:.1f} ms | Max: {stats['max']:.1f} ms"
            )

    if valid_pub:
        jitters = [r["jitter_drops"] for r in valid_pub]
        corrs = [r["buffer_corrections"] for r in valid_pub]
        print(f"\n[STABILNOSC DETEKCJI]")
        print(f"  Srednia liczba zerwan (jitter):  {np.mean(jitters):.2f} / komende")
        print(f"  Srednia liczba korekt bufora:    {np.mean(corrs):.2f} / komende")
    print("=" * 60)


def plot_reaction_times(rows, out_path):
    valid = [r for r in rows if r["verdict"] != "FN_TIMEOUT"]
    if not valid:
        print("Brak danych czasowych do wygenerowania wykresu.")
        return

    indices = np.arange(1, len(valid) + 1)
    t_proc = [r["t_proc_ms"] for r in valid]
    t_confirm = [r["t_confirm_ms"] for r in valid]
    t_seq = [r["t_seq_ms"] for r in valid]
    labels = [f"#{i}\n{r['payload']}" for i, r in enumerate(valid, 1)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Wykres 1: Czasy reakcji w kolejnych probach
    ax = axes[0]
    ax.plot(indices, t_confirm, marker="o", linewidth=2, color="#1f77b4", label="T_confirm (piesc -> ROS 2)")
    if any(v > 0 for v in t_seq):
        seq_idx = [i for i, v in zip(indices, t_seq) if v > 0]
        seq_val = [v for v in t_seq if v > 0]
        ax.plot(seq_idx, seq_val, marker="s", linewidth=2, color="#ff7f0e", label="T_seq (gest -> ROS 2)")
    ax.plot(indices, t_proc, marker="^", linewidth=1.8, color="#2ca02c", label="T_proc (klatka -> ROS 2)")

    ax.set_title("Czasy reakcji w kolejnych transmisjach ROS 2")
    ax.set_xlabel("Numer przeslanej komendy")
    ax.set_ylabel("Czas [ms]")
    ax.set_xticks(indices)
    ax.set_xticklabels(labels, fontsize=8, rotation=25)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    # Wykres 2: Rozklad (wykres pudelkowy)
    ax2 = axes[1]
    box_data = []
    box_labels = []
    for name, arr in [
        ("T_proc\n(klatka)", [v for v in t_proc if v > 0]),
        ("T_confirm\n(piesc)", [v for v in t_confirm if v > 0]),
        ("T_seq\n(sekwencja)", [v for v in t_seq if v > 0]),
    ]:
        if arr:
            box_data.append(arr)
            box_labels.append(name)

    if box_data:
        bp = ax2.boxplot(box_data, patch_artist=True)
        ax2.set_xticks(range(1, len(box_labels) + 1))
        ax2.set_xticklabels(box_labels)
        colors = ["#a1d99b", "#9ecae1", "#fdae6b"]
        for patch, color in zip(bp["boxes"], colors[:len(box_data)]):
            patch.set_facecolor(color)
        ax2.set_title("Rozklad czasow reakcji")
        ax2.set_ylabel("Czas [ms]")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Zapisano wykres czasow reakcji: {out_path}")


def plot_confusion_matrix(rows, out_path):
    bench = [r for r in rows if r["verdict"] in ("TP", "FP_WRONG", "FN_TIMEOUT")]
    if not bench:
        print("Brak rekordow z trybu testowego (klawisz 't') - pomijam macierz pomylek.")
        return

    expected_classes = sorted(set(r["expected"] for r in bench))
    predicted_classes = sorted(set(r["payload"] for r in bench) | set(expected_classes))
    if "TIMEOUT" in predicted_classes:
        predicted_classes.remove("TIMEOUT")
        predicted_classes.append("TIMEOUT")

    matrix = np.zeros((len(expected_classes), len(predicted_classes)), dtype=int)
    for r in bench:
        i = expected_classes.index(r["expected"])
        j = predicted_classes.index(r["payload"])
        matrix[i, j] += 1

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(np.arange(len(predicted_classes)))
    ax.set_yticks(np.arange(len(expected_classes)))
    ax.set_xticklabels(predicted_classes, rotation=25, ha="right")
    ax.set_yticklabels(expected_classes)
    ax.set_xlabel("Komenda wyslana przez system")
    ax.set_ylabel("Komenda zadana (Ground Truth)")

    total = len(bench)
    tp = sum(1 for r in bench if r["verdict"] == "TP")
    acc = (tp / total * 100.0) if total else 0.0
    ax.set_title(f"Macierz pomylek (Skutecznosc: {acc:.1f}%, n={total})")

    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Zapisano macierz pomylek: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analiza wynikow z verification_log.csv i generowanie wykresow.")
    parser.add_argument("--input", default="verification_log.csv", help="Sciezka do pliku CSV z logami")
    parser.add_argument("--out-dir", default="wyniki_weryfikacji", help="Folder na wygenerowane wykresy")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Nie znaleziono pliku: {args.input}")
        sys.exit(1)

    rows = load_log(args.input)
    if not rows:
        print("Plik CSV nie zawiera zadnych pomiarow.")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    print_report(rows)
    plot_reaction_times(rows, os.path.join(args.out_dir, "czasy_reakcji.png"))
    plot_confusion_matrix(rows, os.path.join(args.out_dir, "macierz_pomylek.png"))


if __name__ == "__main__":
    main()
