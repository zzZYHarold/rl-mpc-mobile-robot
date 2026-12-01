"""Generate publication-style bilingual comparison figures from CSV summaries.

By default, reads de-identified CSV summaries in ``docs/data`` and renders
three dual-panel figures (Phase 7C benchmark, PPO selector diagnostics, and
three-start sampling + C0 offline timing). Also supports directories containing
only the ``results-v1.0.0`` subset (``phase7c_clean.csv``, ``selector_300.csv``,
``c0_timing.csv``).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#C2410C"
SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
GRID = "#E2E8F0"
INK = "#1E293B"
MUTED = "#475569"

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "docs" / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"


def configure_style(language: str, font_path: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 1.0,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10.5,
        }
    )
    if font_path is not None:
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
        return

    if language == "zh":
        candidates = (
            "Microsoft YaHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "WenQuanYi Zen Hei",
            "SimHei",
        )
        available = set(font_manager.fontManager.get_font_names())
        for name in candidates:
            if name in available:
                plt.rcParams["font.family"] = name
                return
        raise SystemExit(
            "Chinese labels require a CJK font; install Noto Sans CJK SC or pass --font /path/to/font."
        )

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_phase7c(data_dir: Path, out_path: Path, language: str) -> None:
    zh = language == "zh"
    clean_rows = sorted(
        read_csv(data_dir / "phase7c_clean.csv"),
        key=lambda row: int(row["training_seed"]),
    )
    if [int(row["training_seed"]) for row in clean_rows] != [51, 52, 53]:
        raise ValueError("phase7c_clean.csv must contain training seeds 51, 52, 53")

    reductions = [
        100.0 * (1.0 - float(r["target_correction_median"]) / float(r["baseline_correction_median"]))
        for r in clean_rows
    ]
    mean_red = mean(reductions)

    bench_file = data_dir / "phase7c_benchmark.csv"
    has_bench = bench_file.exists()

    if has_bench:
        bench_rows = read_csv(bench_file)
        lookup = {(r["profile"], r["controller"]): float(r["success_rate"]) * 100.0 for r in bench_rows}
        order = ("pure_ppo", "pure_mpc", "rl_mpc_lambda0", "rl_mpc_lambda_star")
        clean_vals = [lookup[("clean", c)] for c in order]
        mismatch_vals = [lookup[("combined_mismatch", c)] for c in order]
        labels = (
            ["纯 PPO\n(RL-only)", "纯 MPC*\n(真值参考)", "RL+MPC\n(λ=0 基线)", "RL+MPC\n(λ* 候选)"]
            if zh
            else ["Pure PPO\n(RL-only)", "Pure MPC*\n(Oracle ref)", "RL+MPC\n(λ=0 base)", "RL+MPC\n(λ* target)"]
        )

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28}
        )
        xs = list(range(len(order)))
        w = 0.35
        gap = 0.03
        b1 = ax1.bar(
            [x - w / 2 - gap / 2 for x in xs],
            clean_vals,
            w,
            color=NAVY,
            label="标准工况" if zh else "Clean",
            zorder=3,
        )
        b2 = ax1.bar(
            [x + w / 2 + gap / 2 for x in xs],
            mismatch_vals,
            w,
            color=TEAL,
            label="组合扰动 (延迟/摩擦/噪声)" if zh else "Combined mismatch",
            zorder=3,
        )
        style_axes(ax1, "y")
        ax1.set_ylim(0, 118)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax1.set_ylabel("到达率" if zh else "Arrival rate", fontweight="bold", labelpad=6)
        ax1.set_xticks(xs, labels, fontsize=9.8)
        ax1.set_title(
            "(a) 百图新地图到达率对比（全员 0 碰撞）" if zh else "(a) Arrival rate across 100 unseen maps (0 collisions)",
            loc="left",
            color=NAVY,
            fontweight="bold",
            fontsize=11.5,
            pad=12,
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(
                    f"{h:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3.5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=INK,
                )
        ax1.legend(
            loc="upper left",
            ncol=2,
            frameon=False,
            fontsize=9.2,
            handlelength=1.2,
            columnspacing=1.0,
        )
        ax1.text(
            0.03,
            0.50,
            "2,000 回合\n碰撞率 = 0%" if zh else "2,000 episodes\n0% collisions",
            transform=ax1.transAxes,
            fontsize=9.4,
            fontweight="bold",
            color=AMBER,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF7ED", edgecolor=AMBER, linewidth=1.0),
        )
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(5.6, 3.8))

    seeds = [f"Seed {r['training_seed']}" for r in clean_rows]
    sx = list(range(len(seeds)))
    bars_s = ax2.bar(sx, reductions, width=0.48, color=[TEAL, "#18887F", "#2B9D94"], zorder=3)
    ax2.axhline(mean_red, color=AMBER, linestyle="--", linewidth=1.6, zorder=4)
    ax2.text(
        2.36,
        mean_red + 3.0,
        (f"等权均值 +{mean_red:.2f}%" if zh else f"Equal-weight mean +{mean_red:.2f}%"),
        color=AMBER,
        fontsize=9.2,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor=AMBER, linewidth=0.9),
    )
    style_axes(ax2, "y")
    ax2.set_ylim(0, 86)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax2.set_ylabel("修正量中位降幅" if zh else "Median correction drop", fontweight="bold", labelpad=6)
    ax2.set_xticks(sx, seeds, fontsize=10, fontweight="bold")
    ax2.set_title(
        ("(b) λ* 修正量降幅（3/3 种子下降）" if has_bench else "λ* 修正量降幅（3/3 种子下降）")
        if zh
        else ("(b) λ* correction reduction (3/3 seeds)" if has_bench else "λ* correction reduction (3/3 seeds)"),
        loc="left",
        color=NAVY,
        fontweight="bold",
        fontsize=11.5,
        pad=12,
    )
    for bar, val in zip(bars_s, reductions):
        ax2.annotate(
            f"+{val:.1f}%",
            (bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=TEAL,
        )

    fig.subplots_adjust(left=0.075 if has_bench else 0.14, right=0.985, top=0.86, bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_selector_diagnostics(data_dir: Path, out_path: Path, language: str) -> None:
    zh = language == "zh"
    round_rows = read_csv(data_dir / "selector_detach_rounds.csv")
    handoff_rows = read_csv(data_dir / "selector_handoff.csv")

    base_r, base_w, det_r, det_w = [], [], [], []
    for row in round_rows:
        rnd = int(row["round"])
        prob = float(row["weaker_prob"]) * 100.0
        if row["group"] == "full_no_entropy":
            base_r.append(rnd)
            base_w.append(prob)
        elif row["group"] == "full_no_entropy_detached":
            det_r.append(rnd)
            det_w.append(prob)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.28}
    )

    # (a) 64-round learning curve (line chart)
    ax1.axhline(80.0, color=LIGHT_SLATE, linestyle=":", linewidth=1.3, zorder=1)
    ax1.text(2.5, 82.5, "80% 达标线" if zh else "80% threshold", fontsize=8.8, color=MUTED)
    ax1.plot(
        base_r,
        base_w,
        color=NAVY,
        linewidth=2.1,
        label=f"无熵基线 (末轮 {base_w[-1]:.1f}%)" if zh else f"Baseline (final {base_w[-1]:.1f}%)",
        zorder=3,
    )
    ax1.plot(
        det_r,
        det_w,
        color=AMBER,
        linewidth=2.0,
        linestyle="--",
        label=f"sg[·] 阻断 (末轮 {det_w[-1]:.1f}%)" if zh else f"sg[·] detached (final {det_w[-1]:.1f}%)",
        zorder=4,
    )
    ax1.scatter([61, 43], [base_w[60], det_w[42]], color=[NAVY, AMBER], s=36, zorder=5)
    ax1.scatter([64], [det_w[63]], color=AMBER, marker="X", s=64, zorder=6)

    ax1.annotate(
        "更早达标\n(608 vs 962 步)" if zh else "Earlier pass\n(608 vs 962 steps)",
        xy=(43, det_w[42]),
        xytext=(12, 65),
        fontsize=8.8,
        fontweight="bold",
        color=AMBER,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor=AMBER, lw=0.9),
    )
    ax1.annotate(
        f"末两轮退化\n{det_w[-1]:.1f}%" if zh else f"Late drop\n{det_w[-1]:.1f}%",
        xy=(63.5, det_w[63]),
        xytext=(50, 29),
        fontsize=8.8,
        fontweight="bold",
        color=AMBER,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
    )
    style_axes(ax1, "y")
    ax1.set_xlim(1, 66)
    ax1.set_ylim(15, 105)
    ax1.set_xticks([1, 16, 32, 48, 64])
    ax1.set_yticks([20, 40, 60, 80, 100])
    ax1.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax1.set_xlabel("训练轮次 (Round)" if zh else "Training round", fontweight="bold", labelpad=5)
    ax1.set_ylabel("较弱侧正确概率" if zh else "Weaker-side accuracy", fontweight="bold", labelpad=6)
    ax1.set_title(
        "(a) 共享价值梯度阻断学习曲线" if zh else "(a) Shared value-gradient detach curve",
        loc="left",
        color=NAVY,
        fontweight="bold",
        fontsize=11.5,
        pad=12,
    )
    ax1.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.8)

    # (b) Step 41/42 handoff bar chart
    total = len(handoff_rows)
    cols = ("pure_ppo_tick", "mpc_to_ppo_tick", "ppo_to_mpc_tick", "pure_mpc_tick")
    counts = [sum(1 for r in handoff_rows if r[c].strip()) for c in cols]
    rates = [100.0 * c / total for c in counts]
    overrides = sum(int(r["hard_gate_overrides"]) for r in handoff_rows)

    modes = (
        ["纯 PPO", "MPC→\nPPO", "PPO→\nMPC", "纯 MPC"]
        if zh
        else ["Pure\nPPO", "MPC→\nPPO", "PPO→\nMPC", "Pure\nMPC"]
    )
    colors = [LIGHT_SLATE, SLATE, TEAL, NAVY]
    notes = (
        [f"{counts[0]}/{total}\n(3 超时)", f"{counts[1]}/{total}\n(未救回)", f"{counts[2]}/{total}\n(245 步)", f"{counts[3]}/{total}\n(96 步)"]
        if zh
        else [f"{counts[0]}/{total}\n(3 timeout)", f"{counts[1]}/{total}\n(0 rescued)", f"{counts[2]}/{total}\n(245 steps)", f"{counts[3]}/{total}\n(96 steps)"]
    )
    xm = list(range(len(modes)))
    bars = ax2.bar(xm, rates, width=0.52, color=colors, zorder=3)
    style_axes(ax2, "y")
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax2.set_ylabel("到达率" if zh else "Arrival rate", fontweight="bold", labelpad=6)
    ax2.set_xticks(xm, modes, fontsize=9.8, fontweight="bold")
    ax2.set_title(
        f"(b) 第 41/42 步切换对照（{total} 回合）" if zh else f"(b) Step 41/42 handoff ({total} episodes)",
        loc="left",
        color=NAVY,
        fontweight="bold",
        fontsize=11.5,
        pad=12,
    )
    for bar, note, c in zip(bars, notes, colors):
        ax2.annotate(
            note,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEAL if c == TEAL else (NAVY if c == NAVY else SLATE),
        )
    ax2.text(
        0.04,
        0.88,
        f"2,193 步\n安全门改写 = {overrides}" if zh else f"2,193 steps\n{overrides} gate overrides",
        transform=ax2.transAxes,
        fontsize=8.8,
        fontweight="bold",
        color=TEAL,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.9),
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_sampling_and_timing(data_dir: Path, out_path: Path, language: str) -> None:
    zh = language == "zh"
    sel_rows = sorted(
        read_csv(data_dir / "selector_300.csv"),
        key=lambda r: int(r["training_seed"]),
    )
    timing_rows = read_csv(data_dir / "c0_timing.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.0, 1.38], "wspace": 0.28}
    )

    # (a) Three-start interleaved sampling comparison
    methods = [("argmax", 3, "Argmax"), ("sample", 9, "概率采样" if zh else "Sampling")]
    x_pos = [0.0, 1.0]
    w = 0.32
    gap = 0.04
    for arm, shift, color, label in [
        ("A", -w / 2 - gap / 2, SLATE, "原采样 (A)" if zh else "Original (A)"),
        ("B", w / 2 + gap / 2, TEAL, "三起点轮换 (B)" if zh else "Interleaved (B)"),
    ]:
        rates, tags = [], []
        for method, per_seed, _ in methods:
            cnt = sum(int(r[f"{method}_{arm}"]) for r in sel_rows)
            tot = per_seed * len(sel_rows)
            rates.append(100.0 * cnt / tot)
            tags.append(f"{cnt}/{tot}")
        bars = ax1.bar([x + shift for x in x_pos], rates, width=w, color=color, label=label, zorder=3)
        for bar, tag in zip(bars, tags):
            h = bar.get_height()
            if h >= 80.0:
                ax1.annotate(
                    tag,
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=9.4,
                    fontweight="bold",
                    color="white",
                    zorder=5,
                )
            else:
                ax1.annotate(
                    tag,
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3.5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9.4,
                    fontweight="bold",
                    color=INK,
                    zorder=5,
                )

    uniform_rate = 100.0 * 8.0 / 9.0
    ax1.axhline(
        uniform_rate,
        color=AMBER,
        linestyle="--",
        linewidth=1.4,
        label="均匀基线 (8/9)" if zh else "Uniform (8/9)",
        zorder=4,
    )
    style_axes(ax1, "y")
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax1.set_ylabel("300 步到达率" if zh else "300-step arrival rate", fontweight="bold", labelpad=6)
    ax1.set_xticks(x_pos, [m[2] for m in methods], fontsize=10, fontweight="bold")
    ax1.set_title(
        "(a) 三起点轮换采样对照（Seeds 25–27）" if zh else "(a) Interleaved starts (Seeds 25–27)",
        loc="left",
        color=NAVY,
        fontweight="bold",
        fontsize=11.5,
        pad=12,
    )
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=8.6,
        handlelength=1.2,
        columnspacing=0.9,
    )

    # (b) C0 offline 20-call timing line chart
    by_sys: dict[str, list[tuple[int, float]]] = {"WSL": [], "ROS_VM": []}
    for row in timing_rows:
        by_sys[row["system"]].append((int(row["call_index"]), float(row["wall_ms"])))
    for key in by_sys:
        by_sys[key].sort(key=lambda pair: pair[0])

    wsl_idx, wsl_ms = zip(*by_sys["WSL"])
    vm_idx, vm_ms = zip(*by_sys["ROS_VM"])
    wsl_med = median(wsl_ms[1:])
    vm_med = median(vm_ms[1:])

    ax2.axhline(
        80.0,
        color=AMBER,
        linestyle="--",
        linewidth=1.5,
        label="80 ms 实时预算" if zh else "80 ms real-time budget",
        zorder=2,
    )
    ax2.plot(
        vm_idx,
        vm_ms,
        color=TEAL,
        linewidth=2.0,
        marker="o",
        markersize=4.5,
        label=(
            f"ROS 虚拟机 (后续中位 {vm_med:.1f} ms)" if zh else f"ROS VM (subseq. median {vm_med:.1f} ms)"
        ),
        zorder=4,
    )
    ax2.plot(
        wsl_idx,
        wsl_ms,
        color=NAVY,
        linewidth=2.0,
        marker="s",
        markersize=4.2,
        label=(
            f"WSL 本机 (后续中位 {wsl_med:.1f} ms)" if zh else f"WSL host (subseq. median {wsl_med:.1f} ms)"
        ),
        zorder=3,
    )
    ax2.annotate(
        f"冷启动 {vm_ms[0]:.1f} ms" if zh else f"Cold start {vm_ms[0]:.1f} ms",
        xy=(0, vm_ms[0]),
        xytext=(1.8, 104.0),
        fontsize=8.8,
        fontweight="bold",
        color=AMBER,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor=AMBER, lw=0.9),
    )

    style_axes(ax2, "y")
    ax2.set_xlim(-0.6, 19.6)
    ax2.set_ylim(22, 118)
    ax2.set_xticks([0, 4, 8, 12, 16, 19])
    ax2.set_yticks([20, 40, 60, 80, 100])
    ax2.set_xlabel("离线调用序号 (Call index)" if zh else "Offline call index", fontweight="bold", labelpad=5)
    ax2.set_ylabel("单次求解耗时 (ms)" if zh else "Solve time (ms)", fontweight="bold", labelpad=6)
    ax2.set_title(
        "(b) C0 离线 20 次同包求解耗时" if zh else "(b) C0 offline solve latency (20 calls)",
        loc="left",
        color=NAVY,
        fontweight="bold",
        fontsize=11.5,
        pad=12,
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.4)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def generate_all(data_dir: Path, output_dir: Path, language: str, font_path: Path | None) -> list[Path]:
    configure_style(language, font_path)
    written: list[Path] = []

    if (data_dir / "phase7c_clean.csv").exists():
        p = output_dir / f"fig-phase7c-{language}.png"
        plot_phase7c(data_dir, p, language)
        written.append(p)

    if (data_dir / "selector_detach_rounds.csv").exists() and (data_dir / "selector_handoff.csv").exists():
        p = output_dir / f"fig-selector-diag-{language}.png"
        plot_selector_diagnostics(data_dir, p, language)
        written.append(p)

    if (data_dir / "selector_300.csv").exists() and (data_dir / "c0_timing.csv").exists():
        p = output_dir / f"fig-sampling-timing-{language}.png"
        plot_sampling_and_timing(data_dir, p, language)
        written.append(p)

    if not written:
        raise FileNotFoundError(f"No recognized CSV datasets found in {data_dir}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="directory containing CSV summaries (default: docs/data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="output directory for generated PNGs (default: docs/figures)",
    )
    parser.add_argument(
        "--language",
        choices=("en", "zh", "both"),
        default="both",
        help="label language (default: both)",
    )
    parser.add_argument("--font", type=Path, help="optional font file path for Chinese rendering")
    args = parser.parse_args()

    languages = ("zh", "en") if args.language == "both" else (args.language,)
    for lang in languages:
        paths = generate_all(args.directory, args.output_dir, lang, args.font)
        for path in paths:
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
