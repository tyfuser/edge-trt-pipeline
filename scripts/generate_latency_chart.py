#!/usr/bin/env python3
"""Regenerate docs/latency_chart.png from exact measured ./build/bench_pipeline numbers."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Exact real measured numbers from `./build/bench_pipeline`
# Host: Apple M4 (10-core ARM64), Apple Clang 21.0.0, -std=c++17 -O3 -Werror -pthread
SPSC_METRICS = {
    "throughput_mops": 274.42,
    "p50_ns": 41.5,
    "p95_ns": 62.5,
    "p99_ns": 62.5,
    "p999_ns": 146.0,
}

MUTEX_METRICS = {
    "throughput_mops": 52.79,
    "p50_ns": 2083.5,
    "p95_ns": 4145.5,
    "p99_ns": 6375.0,
    "p999_ns": 23500.0,
}

AUTH_METRICS = {
    "cold_mops": 33.79,
    "cold_ns": 29.6,
    "fast_mops": 71.05,
    "fast_ns": 14.1,
    "bg_renews": 111,
}

PIPELINE_SCENARIOS = [
    ("60 FPS\nNominal\n(2 ms)", 2.164, 2.468),
    ("120 FPS\nNominal\n(2 ms)", 2.157, 2.508),
    ("120 FPS\nOverload\nDropOldest", 17.330, 23.840),
    ("120 FPS\nOverload\nDropNewest", 224.539, 224.539),
]


def main() -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        ax.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)

    # --- Panel 1: Queue Handoff Latency (log scale, ns) ---
    labels_q = ["p50", "p95", "p99", "p99.9"]
    spsc_vals = [
        SPSC_METRICS["p50_ns"],
        SPSC_METRICS["p95_ns"],
        SPSC_METRICS["p99_ns"],
        SPSC_METRICS["p999_ns"],
    ]
    mutex_vals = [
        MUTEX_METRICS["p50_ns"],
        MUTEX_METRICS["p95_ns"],
        MUTEX_METRICS["p99_ns"],
        MUTEX_METRICS["p999_ns"],
    ]

    x_q = np.arange(len(labels_q))
    w = 0.36
    bars_spsc = ax1.bar(
        x_q - w / 2,
        spsc_vals,
        w,
        label=f"Lock-Free SPSC ({SPSC_METRICS['throughput_mops']:.2f} M ops/s)",
        color="#38bdf8",
        edgecolor="#0ea5e9",
        linewidth=0.8,
    )
    bars_mutex = ax1.bar(
        x_q + w / 2,
        mutex_vals,
        w,
        label=f"std::mutex Ring ({MUTEX_METRICS['throughput_mops']:.2f} M ops/s)",
        color="#f43f5e",
        edgecolor="#e11d48",
        linewidth=0.8,
    )

    ax1.set_yscale("log")
    ax1.set_ylim(10, 80000)
    ax1.set_xticks(x_q)
    ax1.set_xticklabels(labels_q, fontsize=10, fontweight="bold")
    ax1.set_ylabel("One-Way Handoff Latency (ns, log scale)", color="#e2e8f0", fontsize=10)
    ax1.set_title(
        "1. Lock-Free SPSC vs. std::mutex Ring (200K Ping-Pong)",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax1.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9, loc="upper left")

    for b in bars_spsc:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h * 1.18,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            color="#7dd3fc",
            fontsize=8.5,
            fontweight="bold",
        )
    for b in bars_mutex:
        h = b.get_height()
        lbl = f"{h:,.0f}" if h >= 1000 else f"{h:.1f}"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h * 1.18,
            lbl,
            ha="center",
            va="bottom",
            color="#fda4af",
            fontsize=8.5,
            fontweight="bold",
        )

    p99_ratio = MUTEX_METRICS["p99_ns"] / SPSC_METRICS["p99_ns"]
    tput_ratio = SPSC_METRICS["throughput_mops"] / MUTEX_METRICS["throughput_mops"]
    ax1.annotate(
        f"{p99_ratio:.1f}x lower p99\n{tput_ratio:.2f}x throughput",
        xy=(2 - w / 2, SPSC_METRICS["p99_ns"] * 1.65),
        xytext=(1.35, 680),
        color="#38bdf8",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.2),
    )

    # --- Panel 2: 3-Stage AsyncPipeline E2E Latency (ms) ---
    labels_p = [s[0] for s in PIPELINE_SCENARIOS]
    p50_ms = [s[1] for s in PIPELINE_SCENARIOS]
    p99_ms = [s[2] for s in PIPELINE_SCENARIOS]

    x_p = np.arange(len(labels_p))
    bars_p50 = ax2.bar(
        x_p - w / 2,
        p50_ms,
        w,
        label="E2E p50 (ms)",
        color="#34d399",
        edgecolor="#10b981",
        linewidth=0.8,
    )
    bars_p99 = ax2.bar(
        x_p + w / 2,
        p99_ms,
        w,
        label="E2E p99 (ms)",
        color="#f59e0b",
        edgecolor="#d97706",
        linewidth=0.8,
    )

    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 600.0)
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(labels_p, fontsize=9, fontweight="bold")
    ax2.set_ylabel("End-to-End Latency (ms, log scale)", color="#e2e8f0", fontsize=10)
    ax2.set_title(
        "2. 3-Stage Pipeline Backpressure: DropOldest vs. DropNewest",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax2.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9, loc="upper left")

    for b in bars_p50:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h * 1.15,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            color="#6ee7b7",
            fontsize=8.5,
            fontweight="bold",
        )
    for b in bars_p99:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h * 1.15,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            color="#fcd34d",
            fontsize=8.5,
            fontweight="bold",
        )

    drop_ratio = PIPELINE_SCENARIOS[3][2] / PIPELINE_SCENARIOS[2][2]
    ax2.annotate(
        f"{drop_ratio:.2f}x lower p99\nunder 12 ms overload",
        xy=(2 + w / 2, PIPELINE_SCENARIOS[2][2] * 1.55),
        xytext=(1.05, 110.0),
        color="#fbbf24",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#fbbf24", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.2),
    )

    fig.suptitle(
        "edge-trt-pipeline — C++17 Real-Time Concurrency & Control Benchmarks",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"Measured on Apple M4 (ARM64) · Apple Clang 21.0.0 (-std=c++17 -O3) · "
        f"ControlLeaseMutex authorize_fast(): {AUTH_METRICS['fast_mops']:.2f} M auth/s "
        f"({AUTH_METRICS['fast_ns']:.1f} ns/op, live clock + {AUTH_METRICS['bg_renews']} bg renews) "
        f"vs. {AUTH_METRICS['cold_mops']:.2f} M auth/s mutex",
        ha="center",
        color="#94a3b8",
        fontsize=8.5,
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path = Path(__file__).resolve().parent.parent / "docs" / "latency_chart.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
