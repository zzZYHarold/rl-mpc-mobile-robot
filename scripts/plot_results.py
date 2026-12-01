"""Plot the Phase 7C and three-start comparisons from the results v1 CSVs."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter


def read_by_seed(directory, filename, seeds):
    with (directory / filename).open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["training_seed"]))
    if [int(row["training_seed"]) for row in rows] != list(seeds):
        raise ValueError(f"{filename} has missing or unexpected training seeds")
    return rows


def plot_results(directory, output, language):
    chinese = language == "zh"
    phase = read_by_seed(directory, "phase7c_clean.csv", (51, 52, 53))
    selector = read_by_seed(directory, "selector_300.csv", (25, 26, 27))
    reductions = [
        100 * (1 - float(row["target_correction_median"]) / float(row["baseline_correction_median"]))
        for row in phase
    ]

    navy, teal, gray = "#193652", "#08785e", "#566879"
    fig, (correction, arrivals) = plt.subplots(2, 1, figsize=(6.4, 6.25), layout="constrained")
    for axis in (correction, arrivals):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#b5c2ca")
        axis.tick_params(length=0, pad=7, colors=navy)
        axis.set_axisbelow(True)
        axis.xaxis.grid(color="#dbe1e6", linewidth=0.8)

    correction.set_title("控制修正量中位数的相对降幅" if chinese else "Relative reduction in median control correction",
                         loc="left", color=navy, fontweight="bold", pad=12)
    correction.barh(range(3), reductions, height=0.44, color=teal)
    correction.set_yticks(range(3), [("种子 " if chinese else "Seed ") + row["training_seed"] for row in phase])
    correction.invert_yaxis()
    correction.set_xlim(0, 100)
    correction.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    for index, reduction in enumerate(reductions):
        correction.annotate(f"{reduction:.1f}%", (reduction, index), xytext=(5, 0),
                            textcoords="offset points", va="center", color=navy)
    correction.set_xlabel(("种子等权均值" if chinese else "Equal-weight mean across seeds")
                          + f"   {mean(reductions):.2f}%", color=teal)

    arrivals.set_title("300 步内到达目标的回合" if chinese else "Arrivals within 300 steps",
                       loc="left", color=navy, fontweight="bold", pad=35)
    # The release records three argmax and nine sampled evaluations per seed.
    for arm, offset, color, label in [
        ("A", -0.16, gray, "原采样" if chinese else "Original starts"),
        ("B", 0.16, teal, "三起点轮换" if chinese else "Interleaved starts"),
    ]:
        for index, (method, repeats) in enumerate([("argmax", 3), ("sample", 9)]):
            count = sum(int(row[f"{method}_{arm}"]) for row in selector)
            total = repeats * len(selector)
            rate = 100 * count / total
            y = index + offset
            arrivals.barh(y, rate, height=0.27, color=color, label=label if index == 0 else None)
            arrivals.annotate(f"{count}/{total}", (rate, y), xytext=(5, 0),
                              textcoords="offset points", va="center", color=navy)
    arrivals.set_yticks([0, 1], ["Argmax", "概率采样" if chinese else "Sampling"])
    arrivals.invert_yaxis()
    arrivals.set_xlim(0, 100)
    arrivals.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    arrivals.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
                    fontsize=9, borderaxespad=0)
    arrivals.set_xlabel("到达率（条末标出到达数 / 回合数）" if chinese else "Arrival rate (labels give arrivals / episodes)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted results-v1 directory")
    parser.add_argument("--output", type=Path, default=Path("results/comparisons.png"))
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--font", type=Path, help="optional font file for the selected language")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    elif args.language == "zh":
        for name in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei"):
            if name in font_manager.fontManager.get_font_names():
                plt.rcParams["font.family"] = name
                break
        else:
            parser.error("Chinese labels require a CJK font; pass --font /path/to/font")
    plot_results(args.directory, args.output, args.language)
