"""Render aggregate evaluation figures; install matplotlib to regenerate."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
models = report["models"]
INK = "#172D36"
MUTED = "#465D67"
TEAL = "#0E6E67"
RUST = "#AA4A2B"
BLUE = "#315C83"
GRID = "#D9E2E5"

fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.35, 1]})
fig.subplots_adjust(left=.09, right=.96, top=.735, bottom=.23, wspace=.35)
fig.text(.09, .91, "Fraud Graph · Đánh giá ngoài mẫu theo thời gian",
         fontsize=21, weight="bold", color=INK)
split = report["split"]
fig.text(.09, .84, f"Elliptic · bước 35–49 · {split['test_labeled']:,} giao dịch có nhãn · "
         f"{split['test_positive']:,} giao dịch illicit", fontsize=11, color=MUTED)

ax = axes[0]
for key, title, color, style in [
    ("local", "Đặc trưng local", BLUE, "--"),
    ("local_and_inputs", "Local + cạnh vào", TEAL, "-"),
    ("inputs_only", "Chỉ cấu trúc cạnh vào", RUST, ":"),
]:
    model = models[key]
    curve = model["pr_curve"]
    ap = model["test"]["average_precision"]
    ax.plot(curve["recall"], curve["precision"], linestyle=style, linewidth=2.6,
            color=color, label=f"{title}  ·  AP {ap:.3f}")
base = split["test_positive"] / split["test_labeled"]
ax.axhline(base, color=MUTED, alpha=.65, linewidth=1.2, label=f"Tỷ lệ lớp dương  ·  {base:.1%}")
ax.set(title="Precision–recall trên toàn tập test", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.04))
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower left", bbox_to_anchor=(0, 0.13), fontsize=8.4, framealpha=.96)

ax = axes[1]
periods = models["local_and_inputs"]["test_slices"]
windows = [periods["steps_35_42"], periods["steps_43_49"]]
recalls = [p["recall_labeled"] for p in windows]
ax.bar(["Bước 35–42", "Bước 43–49"], recalls, width=.55, color=[TEAL, RUST], zorder=3)
for index, values in enumerate(windows):
    ax.text(index, recalls[index] + .027, f"{recalls[index]:.1%}  ({values['tp']}/{values['n_positive']})",
            ha="center", va="bottom", fontsize=10, weight="bold", color=INK)
ax.set(title="Recall khi giữ nguyên ngưỡng validation", ylabel="Recall của local + cạnh vào", ylim=(0, 1.07))

for axis in axes:
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.title.set_fontweight("bold")
    axis.title.set_color(INK)
    axis.grid(axis="y", color=GRID, zorder=0)
    axis.tick_params(colors=MUTED, length=0, pad=6)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)

fig.text(.09, .095, "Ngưỡng chọn trên bước 28–34 với ngân sách cảnh báo 5% trên mọi giao dịch.",
         fontsize=9.5, color=MUTED)
fig.text(.09, .055, "Precision và recall chỉ tính trên giao dịch đã có nhãn.",
         fontsize=9.5, color=MUTED)
fig.savefig(ROOT / "evaluation.png", dpi=150, facecolor="white")
