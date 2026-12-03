"""Plot the aggregate queue replay. Install matplotlib to regenerate the image."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    folder = Path(__file__).resolve().parent
    replay = json.loads((folder / "monitoring-replay.json").read_text(encoding="utf-8"))
    budget = replay["review_budget"]
    model = replay["models"]["local_and_inputs"]
    windows = model["windows"]
    steps = [row["step"] for row in windows]
    teal, blue, rust, ink = "#126A60", "#365C86", "#A54427", "#1D3038"

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.4), sharex=True)
    fig.subplots_adjust(left=.105, right=.97, top=.83, bottom=.17, hspace=.68)
    fig.text(.105, .937, "Fraud Graph · Mất tín hiệu từ bước 43", fontsize=23, weight="bold", color=ink)
    fig.text(.105, .89, "Elliptic · LightGBM local + cạnh vào · Mô hình và ngưỡng cố định", fontsize=11, color=ink)

    alert, caught, ranking = axes
    alert.plot(steps, [row["fixed"]["alert_rate"] for row in windows], color=blue, label="Ngưỡng cố định", marker="o")
    alert.plot(steps, [row["batch"]["alert_rate"] for row in windows], color=teal, label="Top 5% cuối bước", linestyle="--")
    alert.axhline(budget / 2, color=rust, linestyle=":", label="Cảnh báo thiếu tải (<2,5%)")
    alert.set(title="Tỷ lệ giao dịch vào hàng đợi", ylim=(0, .078))
    alert.yaxis.set_major_formatter(PercentFormatter(1))
    alert.legend(loc="upper right", ncols=3, fontsize=8, frameon=False)

    caught.bar([s - .17 for s in steps], [row["fixed"]["positives_caught"] for row in windows],
               width=.32, color=blue)
    caught.bar([s + .17 for s in steps], [row["batch"]["positives_caught"] for row in windows],
               width=.32, color=teal)
    caught.set(title="Giao dịch bất hợp pháp đã có nhãn và được phát hiện", ylim=(0, 180))
    caught.text(46, 77, "Bước 43–49\n 0/169 theo ngưỡng cố định\n 2/169 với top 5%", ha="center", color=ink, fontsize=9)

    ranking.plot(steps, [row["average_precision"] for row in windows], color=teal, marker="o", label="Average precision")
    ranking.plot(steps, [row["fixed"]["positives"] / row["fixed"]["labeled"] for row in windows],
                 color=rust, linestyle="--", label="Tỷ lệ lớp dương có nhãn")
    ranking.set(title="Chất lượng xếp hạng trong phần dữ liệu có nhãn", ylim=(0, 1.04), xlabel="Bước thời gian")
    ranking.legend(loc="upper right", fontsize=8, frameon=False)

    for ax in axes:
        ax.axvspan(42.5, 49.5, color="#FAECE5", zorder=0)
        ax.set_xlim(34.5, 49.5)
        ax.set_xticks(steps)
        ax.grid(axis="y", color="#DDE6E8", zorder=0)
        ax.title.set_fontweight("bold")
        ax.title.set_color(ink)
        ax.title.set_position((0, 1))
        ax.title.set_ha("left")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#DDE6E8")
        ax.tick_params(length=0, colors=ink)

    fig.text(.105, .065, "Hàng đợi tính trên mọi giao dịch. AP và số ca phát hiện chỉ dùng giao dịch đã có nhãn.",
             fontsize=10, color=ink)
    fig.text(.105, .038, "Top 5% dùng điểm của toàn bộ giao dịch trong mỗi bước và có thể chạy khi bước đã kết thúc.",
             fontsize=10, color=ink)
    fig.savefig(folder / "monitoring-replay.png", dpi=140, facecolor="white")


if __name__ == "__main__":
    main()
