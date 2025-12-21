import json

import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text
from matplotlib.axes import Axes

with open("stats.json", "r") as f:
    data = json.load(f)

data: dict[str, dict[str, float]]


def plot_curves(axs):
    def plot_curve(
        ax: Axes,
        x_key: str,
        y_key: str,
        x_label: str,
        y_label: str,
    ):
        xd = {k: v[x_key] for k, v in data.items()}
        yd = {k: v[y_key] for k, v in data.items()}

        ax.plot(list(xd.values()), list(yd.values()), marker=".")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        texts = []
        for i, ((k, x), (_, y)) in enumerate(zip(xd.items(), yd.items())):
            text = ax.text(
                x,
                y,
                f"{i + 2}",
            )
            texts.append(text)

        adjust_text(texts, list(xd.values()), list(yd.values()), ax=ax)

    # fig, axs = plt.subplots(3, 1, figsize=(5, 6), layout="constrained", sharex=True)
    plot_curve(axs[0], "Latency", "FID-10K", "", "FID-10K ↓")
    plot_curve(axs[1], "Latency", "CLIPScore", "", "CLIPScore ↑")
    plot_curve(axs[2], "Latency", "ARNIQA", "Latency ↓", "ARNIQA ↑")
    # fig.savefig("curves.png", dpi=300)


def plot_scatter(ax):
    # fig, ax = plt.subplots(1, 1, figsize=(7, 5), layout="constrained")

    fps = [(1 / v["Latency"]) for v in data.values()]
    clip = [v["CLIPScore"] for v in data.values()]
    arniqa = [v["ARNIQA"] for v in data.values()]

    sc = ax.scatter(
        x=arniqa, y=clip, s=[100 * x**2 for x in fps], c=np.linspace(0, 1, len(fps))
    )
    ax.set_xlabel("ARNIQA ↑")
    ax.set_ylabel("CLIPScore ↑")

    handles, labels = sc.legend_elements(
        prop="sizes",
        alpha=0.6,
        num=5,
        func=lambda s: np.sqrt(s / 100),
    )
    ax.legend(
        handles,
        labels,
        loc="upper right",
        title="Images/sec ↑",
    )

    texts = []
    for i, (x, y) in enumerate(zip(arniqa, clip)):
        text = ax.text(
            x,
            y,
            f"{i + 2}",
        )
        texts.append(text)

    adjust_text(texts, arniqa, clip, ax=ax, objects=sc)

    ax.set_ybound(upper=32.1)


def plot_steps():
    fig = plt.figure(figsize=(12, 4), layout="constrained")
    gs = fig.add_gridspec(3, 2)
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[2, 1])
    ax1.set_xticks([])
    ax2.set_xticks([])

    plot_curves([ax1, ax2, ax3])
    plot_scatter(ax0)
    fig.savefig("plot.pdf", dpi=300)


def plot_latencies():
    fig, ax = plt.subplots(1, 1, figsize=(12, 3), layout="constrained")

    with open("latencies-client.json", "r") as f:
        latencies = json.load(f)
        latencies = [x * 0.001 for x in latencies]

    p99 = np.percentile(latencies, 99)
    p95 = np.percentile(latencies, 95)
    p90 = np.percentile(latencies, 90)
    p50 = np.percentile(latencies, 50)
    mean = np.mean(latencies)

    ax.hist(latencies, bins=10, alpha=0.8)
    ax.axvline(p99, label="p99", c="red", linestyle=":")
    ax.axvline(p90, label="p90", c="orange", linestyle="-.")
    ax.axvline(p50, label="p50", c="green", linestyle="--")
    ax.axvline(mean, label="Mean", c="blue", linestyle="-")
    # ax.set_xbound(0.61, 0.65)
    ax.set_xlabel("Latency (s)")
    ax.set_ylabel("Count")

    ax.legend()

    fig.savefig("latency-client.png", dpi=300)


# plot_scatter()
# plot_latencies()
plot_steps()
