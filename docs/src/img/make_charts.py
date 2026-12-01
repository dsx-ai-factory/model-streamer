# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draws the figures of benchmarks.md from the numbers in its tables.

    python3 docs/src/img/make_charts.py

Writes a light and a dark PNG of each figure next to this file. The load time by storage figure has a light
PNG only.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = pathlib.Path(__file__).parent

# model, GPUs, size in GiB
MODELS = [
    ("Qwen3-32B", 1, 61.02),
    ("Qwen3-Next\n80B", 2, 151.49),
    ("Nemotron 3.5\nSuper VL 120B", 4, 231.82),
    ("DeepSeek-R1", 8, 641.29),
]
STORAGE = ["Local NVMe", "NFS (multipath)", "S3 (SeaweedFS)"]
CEILING = [91, 38, 19]  # GiB/s
# load time in seconds and throughput in GiB/s, per storage, per model
STREAMER_S = [[1.53, 4.68, 4.15, 10.73], [3.28, 8.55, 10.26, 28.04], [4.07, 10.34, 14.00, 41.01]]
STREAMER_GIBPS = [[39.9, 32.4, 55.9, 59.8], [18.6, 17.7, 22.6, 22.9], [15.0, 14.7, 16.6, 15.6]]
INSTANT_S = [[2.50, 6.36, 4.79, 11.04], [7.01, 9.53, 14.40, 41.91], [6.72, 14.70, 20.83, 70.46]]
SAFETENSORS_S = [5.86, 18.83, 38.89, 122.57]  # local NVMe only

# Every chart color is NVIDIA green, #76B900, or a darker or lighter tint of it.
# Every chart color is NVIDIA green, #76B900, or a darker or lighter step of it.
GREEN = "#76B900"
DARK_GREEN = "#3F8500"
LIGHT_GREEN = "#B5DE63"
THEMES = {
    "": dict(bg="#FFFFFF", fg="#1A1A1A", muted="#8A8A8A", grid="#E3E3E3", baseline=LIGHT_GREEN, far="#DCEFB4",
             line=DARK_GREEN, greens=[DARK_GREEN, GREEN, LIGHT_GREEN]),
    "-dark": dict(bg="#161616", fg="#F0F0F0", muted="#A0A0A0", grid="#333333", baseline=DARK_GREEN, far="#28540A",
                  line=LIGHT_GREEN, greens=[DARK_GREEN, GREEN, LIGHT_GREEN]),
}
for name in ("Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break


def style(fig, axes, t):
    fig.patch.set_facecolor(t["bg"])
    for ax in axes:
        ax.set_facecolor(t["bg"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(t["muted"])
        ax.tick_params(axis="y", colors=t["muted"], length=0, labelsize=11)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, color=t["grid"], linewidth=1)
        ax.set_axisbelow(True)


def model_labels(ax, t, fontsize=11):
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([])
    for i, (name, gpus, gib) in enumerate(MODELS):
        ax.text(i, -0.04, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=fontsize, fontweight="bold", color=t["fg"], linespacing=1.15)
        sub = f"{gpus} GPU{'s' if gpus > 1 else ''}\n{gib:.0f} GiB"
        ax.text(i, -0.20, sub, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=fontsize - 1, color=t["muted"], linespacing=1.2)


SHORT = ["Qwen3-32B", "Qwen3-Next", "Nemotron", "DeepSeek-R1"]


def panel_ticks(ax, t):
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{SHORT[i]}\n{g} GPU{'s' if g > 1 else ''}" for i, (_, g, _) in enumerate(MODELS)],
                       fontsize=7.5, color=t["fg"], linespacing=1.3)


def legend(fig, handles, labels, t, y=0.965):
    leg = fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
                     bbox_to_anchor=(0.5, y), fontsize=12, handlelength=1, handleheight=1,
                     columnspacing=2)
    for text in leg.get_texts():
        text.set_color(t["fg"])


def bars(ax, xs, values, color, width, fmt, t, bold=True, size=10.5):
    rects = ax.bar(xs, values, width, color=color, zorder=3)
    for x, v in zip(xs, values):
        ax.text(x, v, fmt(v), ha="center", va="bottom", fontsize=size,
                fontweight="bold" if bold else "normal", color=t["fg"], zorder=4)
    return rects


def fig_load_time(t, suffix):
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    style(fig, [ax], t)
    w = 0.26
    handles = []
    for s in range(3):
        xs = [i + (s - 1) * (w + 0.02) for i in range(4)]
        r = bars(ax, xs, STREAMER_S[s], t["greens"][s], w, lambda v: f"{v:.1f}", t)
        handles.append(r[0])
    ax.set_ylim(0, 48)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("seconds", color=t["muted"], fontsize=11)
    model_labels(ax, t)
    legend(fig, handles, STORAGE, t, y=0.915)
    fig.text(0.04, 0.965, "Model Streamer", fontsize=15, fontweight="bold", color=t["fg"], va="top")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.24)
    fig.savefig(OUT / f"load-time-by-storage{suffix}.png", facecolor=t["bg"])
    plt.close(fig)


def fig_ceiling(t, suffix):
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.0), dpi=200)
    style(fig, axes, t)
    for s, ax in enumerate(axes):
        ceil = CEILING[s]
        xs = range(4)
        bars(ax, xs, STREAMER_GIBPS[s], GREEN, 0.62, lambda v: f"{v:.1f}", t)
        for x, v in zip(xs, STREAMER_GIBPS[s]):
            ax.text(x, ceil * 0.025, f"{v / ceil:.0%}", ha="center", va="bottom", fontsize=9.5,
                    fontweight="bold", color="#10200A" if True else t["fg"], zorder=5)
        ax.axhline(ceil, color=t["line"], linewidth=1.3, linestyle=(0, (4, 3)), zorder=2)
        ax.text(3.45, ceil * 0.985, f"ceiling {ceil} GiB/s", ha="right", va="top", fontsize=10,
                color=t["line"], fontweight="bold")
        ax.set_ylim(0, ceil * 1.16)
        ax.set_xlim(-0.55, 3.55)
        ax.set_title(STORAGE[s], fontsize=12, fontweight="bold", color=t["fg"], pad=12)
        panel_ticks(ax, t)
        ax.set_yticks([[0, 20, 40, 60, 80], [0, 10, 20, 30, 40], [0, 5, 10, 15, 20]][s])
        ax.tick_params(axis="y", labelsize=10)
        if s == 0:
            ax.set_ylabel("GiB/s", color=t["muted"], fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.77, bottom=0.14, wspace=0.26)
    fig.text(0.04, 0.975, "Model Streamer throughput", fontsize=15, fontweight="bold",
             color=t["fg"], va="top")
    fig.text(0.04, 0.905, "Above each bar: GiB/s. At the base of each bar: share of the storage ceiling.",
             fontsize=10, color=t["muted"], va="top")
    fig.savefig(OUT / f"throughput-vs-ceiling{suffix}.png", facecolor=t["bg"])
    plt.close(fig)


def fig_comparison(t, suffix):
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.4), dpi=200)
    style(fig, axes, t)
    for s, ax in enumerate(axes):
        # Safetensors was run from local NVMe only, so that panel has a third bar
        series = [(INSTANT_S[s], t["baseline"]), (STREAMER_S[s], GREEN)]
        if s == 0:
            series.insert(0, (SAFETENSORS_S, t["far"]))
        w = (0.76 if len(series) == 2 else 0.86) / len(series)
        handles = []
        for k, (values, color) in enumerate(series):
            xs = [i + (k - (len(series) - 1) / 2) * (w + 0.02) for i in range(4)]
            handles.append(bars(ax, xs, values, color, w, lambda v: f"{v:.1f}", t, size=8 if len(series) == 2 else 6.5)[0])
        top = max(max(values) for values, _ in series) * 1.06
        ax.set_ylim(0, top * 1.08)
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(STORAGE[s], fontsize=12, fontweight="bold", color=t["fg"], pad=12)
        panel_ticks(ax, t)
        ax.tick_params(axis="y", labelsize=10)
        if s == 0:
            ax.set_ylabel("seconds", color=t["muted"], fontsize=11)
            first = handles
    legend(fig, first, ["Safetensors (local NVMe only)", "InstantTensor (S3: download + load)", "Model Streamer"],
           t, y=0.905)
    fig.text(0.04, 0.985, "Load time", fontsize=15, fontweight="bold", color=t["fg"], va="top")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.14, wspace=0.26)
    fig.savefig(OUT / f"comparison-load-time{suffix}.png", facecolor=t["bg"])
    plt.close(fig)


for suffix, theme in THEMES.items():
    if not suffix:  # this figure has no dark variant
        fig_load_time(theme, suffix)
    fig_ceiling(theme, suffix)
    fig_comparison(theme, suffix)
