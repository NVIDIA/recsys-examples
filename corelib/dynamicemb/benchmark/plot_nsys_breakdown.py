# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot exclusive kernel intervals and a sample iteration from DynamicEmb traces."""

import argparse
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from nsys_breakdown import ensure_sqlite, iter_activity_records, load_nvtx_and_kernels

INK = "#10293C"
MUTED = "#465D71"
LIGHT = "#E2E9EF"
HIGHLIGHT = "#097B6C"
EXCHANGE = "Exchange alone"
GATHER = "Ready gather alone"
SETUP = "Exchange setup"
PAIR = "Exchange + ready gather"
SETUP_PAIR = "Setup + ready gather"
OTHER_OVERLAP = "Other concurrent kernels"
GAP = "No kernel running"
OVERLAPS = (PAIR, SETUP_PAIR, OTHER_OVERLAP)

# Insertion order sets the clockwise order and the legend order.
GROUPS = {
    "Forward": (
        "#254D75",
        {
            "Input & unique": "#B1CDE3",
            "Key placement": "#487DAC",
            "Storage lookup": "#487DAC",
            SETUP: "#89A8CF",
            SETUP_PAIR: "#A66E0F",
            EXCHANGE: "#DA8331",
            PAIR: HIGHLIGHT,
            GATHER: "#54BEB3",
            "Pending gather": "#95DAD0",
            "Output": "#54BEB3",
        },
    ),
    "Backward": (
        "#695093",
        {
            "Grad setup & unpin": "#CEBCE5",
            "Reduce gradients": "#AC90D0",
            "Optimizer update": "#8865B8",
        },
    ),
    "Concurrent": ("#097B6C", {OTHER_OVERLAP: "#248E88"}),
    "Gaps": ("#A9B6C1", {GAP: "#C9D1DA"}),
}
COLORS = {op: color for _, entries in GROUPS.values() for op, color in entries.items()}


class Kernel(NamedTuple):
    start: int
    end: int
    stream: int
    op: str


def classify_kernel(record, main_stream):
    if record["phase"] == "backward":
        return {
            "reduce_grads": "Reduce gradients",
            "optimizer_update_fused": "Optimizer update",
        }.get(record["op"], "Grad setup & unpin")

    stages = record["parent_stages"]
    if "inclusive_key_placement" in stages:
        return "Key placement"
    if "inclusive_value_exchange" in stages:
        name = record["kernel_name"]
        if name == "exchange_flat_rows_kernel":
            return EXCHANGE
        # The victim snapshot uses the same load kernel on the main stream.
        # A PDL gather is launched under exchange_rows on that stream too.
        if name.startswith("load_from_flat_table_kernel") and (
            record["stream_id"] != main_stream or record["op"] == "exchange_rows"
        ):
            return GATHER
        return SETUP
    if "_prefetch_hbm_direct_path" in stages or record["op"] == "storage_find":
        return "Storage lookup"
    if "dynamicemb_prefetch" in stages:
        return "Input & unique"
    return "Output"


def classify_step(records):
    # Input preprocessing runs on the producer stream before any auxiliary work.
    main_stream = min(records, key=lambda r: r["start"])["stream_id"]
    kernels = [
        Kernel(
            r["start"],
            r["start"] + r["duration_ns"],
            r["stream_id"],
            classify_kernel(r, main_stream),
        )
        for r in records
    ]
    if any(k.op == GATHER for k in kernels):
        kernels = [
            k._replace(op="Pending gather")
            if k.op == "Output" and r["op"] == "load_from_flat"
            else k
            for k, r in zip(kernels, records)
        ]
    return sorted(kernels)


def interval_label(active):
    if not active:
        return GAP
    if len(active) == 1:
        return next(iter(active.values()))
    if len(active) == 2:
        ops = set(active.values())
        if ops == {EXCHANGE, GATHER}:
            return PAIR
        if ops == {SETUP, GATHER}:
            return SETUP_PAIR
    return OTHER_OVERLAP


def exclusive_intervals(kernels):
    """Partition the step at every GPU start/end. Track launches by ID even
    when two instances of the same kernel run concurrently."""
    events = []
    for i, kernel in enumerate(kernels):
        events.append((kernel.start, True, i))
        events.append((kernel.end, False, i))
    active = {}
    previous = min(k.start for k in kernels)
    for time, starts, i in sorted(events):
        if time > previous:
            yield previous, time, interval_label(active)
        if starts:
            active[i] = kernels[i].op
        else:
            del active[i]
        previous = time


def summarize(steps):
    totals = Counter()
    kernel_sum = 0
    for kernels in steps.values():
        kernel_sum += sum(k.end - k.start for k in kernels)
        for start, end, op in exclusive_intervals(kernels):
            totals[op] += end - start
    scale = len(steps) * 1e6
    return kernel_sum / scale, {op: ns / scale for op, ns in totals.items()}


def gpu_name(sqlite_path):
    with closing(sqlite3.connect(sqlite_path)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='TARGET_INFO_GPU'"
        ).fetchone():
            return ""
        models = [
            row[0] for row in db.execute("SELECT DISTINCT name FROM TARGET_INFO_GPU")
        ]
    return models[0].removeprefix("NVIDIA ") if len(models) == 1 else ""


def chart_title(config, gpu):
    fields = config.partition("_pool=")[0].split("_", 4)
    if len(fields) < 5:
        return config
    optimizer, mode = fields[3:]
    ratio = re.search(r"_cfr=([^_]+)", config)
    mapping = re.search(r"_value_row_mapping=([^_]+)", config)
    storage = {"gpu": "All HBM", "no_hbm": "All DDR", "no_caching": "Hybrid"}.get(
        mode, mode.title()
    )
    if mode == "caching" and ratio:
        storage = f"Cache footprint {ratio[1]}"
    parts = [
        "DynamicEmb",
        {"adam": "Adam", "sgd": "SGD"}.get(optimizer, optimizer),
        storage,
        mapping[1].upper() if mapping else "",
        gpu,
    ]
    return "   /   ".join(filter(None, parts))


def label(fig, x, y, text, size=11, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def draw_slice(ax, outer, width, start, degrees, color, text, text_color):
    ax.add_patch(
        Wedge(
            (0, 0),
            outer,
            start - degrees,
            start,
            width=width,
            facecolor=color,
            edgecolor="white",
            lw=min(1.65, degrees * 0.5),
        )
    )
    if degrees < (25 if outer == 1 else 38):
        return
    angle = start - degrees / 2
    radius = outer - width / 2
    ax.text(
        radius * math.cos(math.radians(angle)),
        radius * math.sin(math.radians(angle)),
        text,
        ha="center",
        va="center",
        color=text_color,
        weight="bold",
        fontsize=10.5,
        rotation=angle % 180 - 90,
    )


def draw_sunburst(fig, times, num_steps):
    span = sum(times.values())
    ax = fig.add_axes([0.026, 0.307, 0.436, 0.515], aspect="equal")
    ax.axis("off")
    ax.set(xlim=(-1.06, 1.06), ylim=(-1.06, 1.06))
    ax.text(
        0,
        0.068,
        f"{span:.3f} ms",
        fontsize=19,
        color=INK,
        weight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0, -0.085, "Mean step span", fontsize=11, color=MUTED, ha="center", va="center"
    )

    label(fig, 0.492, 0.802, f"Mean over {num_steps} steps", 12, INK, True)
    label(fig, 0.835, 0.802, "ms / step", 10, MUTED, True, "right")
    label(fig, 0.945, 0.802, "% of span", 10, MUTED, True, "right")
    angle, y = 90, 0.763
    num_groups = sum(
        bool(entries.keys() & times.keys()) for _, entries in GROUPS.values()
    )
    spacing = min(0.035, 0.467 / (len(times) + 1.35 * num_groups))
    for group, (base, entries) in GROUPS.items():
        subtotal = sum(times.get(op, 0) for op in entries)
        if not subtotal:
            continue
        draw_slice(ax, 0.719, 0.268, angle, 360 * subtotal / span, base, group, "white")
        label(fig, 0.492, y, group, 11, INK, True)
        label(fig, 0.835, y, f"{subtotal:.3f}", 11, INK, True, "right")
        label(fig, 0.945, y, f"{subtotal/span:.1%}", 11, INK, True, "right")
        y -= spacing
        for op, color in entries.items():
            if op not in times:
                continue
            fraction = times[op] / span
            text = ("Overlap\n" if op == PAIR else "") + f"{fraction:.1%}"
            dark = op in (
                GATHER,
                GAP,
                "Reduce gradients",
                EXCHANGE,
                "Output",
                "Input & unique",
                "Pending gather",
                "Grad setup & unpin",
                SETUP,
            )
            draw_slice(
                ax,
                1,
                0.281,
                angle,
                360 * fraction,
                color,
                text,
                INK if dark else "white",
            )
            angle -= 360 * fraction
            bold = op == PAIR
            if bold:
                fig.add_artist(
                    Rectangle(
                        (0.485, y - spacing / 2),
                        0.471,
                        spacing,
                        transform=fig.transFigure,
                        color="#E4F5F1",
                        zorder=-1,
                    )
                )
            fig.add_artist(
                Rectangle(
                    (0.499, y - 0.005),
                    0.009,
                    0.010,
                    color=color,
                    transform=fig.transFigure,
                )
            )
            ink = HIGHLIGHT if bold else MUTED
            label(fig, 0.519, y, op, 10.7, ink, bold)
            label(fig, 0.835, y, f"{times[op]:.3f}", 10.7, ink, bold, "right")
            label(fig, 0.945, y, f"{fraction:.1%}", 10.7, ink, bold, "right")
            y -= spacing
        y -= 0.35 * spacing


def draw_timeline(fig, iteration, kernels):
    origin = kernels[0].start
    span = (max(k.end for k in kernels) - origin) / 1e6
    # PDL can overlap two kernels on one stream. Give them separate lanes
    # so neither bar hides the other.
    lane_ends = {}
    lanes = []
    for kernel in kernels:
        lane = 0
        while lane_ends.get((kernel.stream, lane), kernel.start) > kernel.start:
            lane += 1
        lane_ends[kernel.stream, lane] = kernel.end
        lanes.append((kernel.stream, lane))
    rows = {key: i for i, key in enumerate(lane_ends)}
    num_streams = len({k.stream for k in kernels})
    concurrent = [
        (a, b, op) for a, b, op in exclusive_intervals(kernels) if op in OVERLAPS
    ]
    labels = [f"Stream  {stream}" for stream, _ in rows]
    if concurrent:
        labels.append("Overlap")
    heading = "1 CUDA stream" if num_streams == 1 else f"{num_streams} CUDA streams"
    label(fig, 0.05, 0.268, f"Iteration {iteration}    /    {heading}", 14, INK, True)
    label(fig, 0.948, 0.268, f"{span:.3f} ms span", 12, MUTED, True, "right")

    ax = fig.add_axes([0.146, 0.113, 0.801, 0.122])
    ax.set(xlim=(0, span), ylim=(len(labels) - 0.5, -0.5))
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=10, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT)

    def draw_bar(row, start, end, op):
        left = (start - origin) / 1e6
        width = (end - start) / 1e6
        ax.barh(
            row,
            width,
            left=left,
            height=0.72 if len(labels) > 1 else 0.45,
            color=COLORS[op],
        )
        if width < 0.10 * span:
            return
        name = {EXCHANGE: "Exchange", GATHER: "Ready gather", PAIR: "Concurrent"}.get(
            op, op
        )
        text = f"{width:.3f} ms"
        if width > 0.24 * span:
            text = f"{name}    {text}"
        ax.text(
            left + width / 2,
            row,
            text,
            color="white" if op in OVERLAPS else INK,
            weight="bold",
            va="center",
            ha="center",
            fontsize=10,
        )

    for kernel, lane in zip(kernels, lanes):
        draw_bar(rows[lane], kernel.start, kernel.end, kernel.op)
    for start, end, op in concurrent:
        draw_bar(len(rows), start, end, op)


def plot_config(config, gpu, steps, iteration, output):
    kernel_sum, times = summarize(steps)
    span = sum(times.values())
    gaps = times.get(GAP, 0)
    # If three kernels run together, the sum includes two extra copies of that interval.
    duplicate_ms = max(0.0, kernel_sum - (span - gaps))
    overlap = sum(times.get(op, 0) for op in OVERLAPS)
    deduction = (
        "overlap"
        if math.isclose(duplicate_ms, overlap, abs_tol=1e-9)
        else "duplicate time"
    )
    if PAIR in times:
        subtitle = (
            f"Exchange and ready gather overlap for {times[PAIR]:.3f} ms per step"
        )
    elif overlap:
        subtitle = f"Concurrent kernels occupy {overlap:.3f} ms per step"
    else:
        subtitle = f"Kernels run sequentially for {kernel_sum:.3f} ms per step"
    fig = plt.figure(figsize=(13.4, 10.6), facecolor="white")
    title = chart_title(config, gpu)
    label(fig, 0.05, 0.953, title, min(21, 1450 / len(title)), INK, True)
    label(fig, 0.05, 0.902, subtitle, 15, HIGHLIGHT, True)
    label(
        fig,
        0.05,
        0.862,
        f"{kernel_sum:.3f} ms summed kernels    −    {duplicate_ms:.3f} ms {deduction}"
        f"    +    {gaps:.3f} ms gaps    =    {span:.3f} ms from first kernel start to last finish",
        11.5,
        MUTED,
    )
    for y in (0.838, 0.294):
        fig.add_artist(
            plt.Line2D(
                [0.049, 0.951],
                [y, y],
                color=LIGHT,
                linewidth=1,
                transform=fig.transFigure,
            )
        )
    draw_sunburst(fig, times, len(steps))
    draw_timeline(fig, iteration, steps[iteration])
    label(
        fig,
        0.05,
        0.054,
        "Timeline in milliseconds from the first kernel. Concurrent kernels count once in the sunburst.",
        10,
        MUTED,
    )
    num_kernels = sum(map(len, steps.values()))
    label(
        fig,
        0.05,
        0.030,
        f"{num_kernels:,} GPU kernels     /     Copy engines excluded. Gaps may include transfers.",
        9,
        MUTED,
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)
    print(
        f"{output}  ({len(steps)} steps, {span:.3f} ms span, {overlap:.3f} ms overlap)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Nsight Systems reports or exported SQLite traces",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        help="NVTX iteration ID for the timeline (default: middle step)",
    )
    parser.add_argument(
        "--out-dir", type=Path, help="PNG directory (default: next to each trace)"
    )
    args = parser.parse_args()
    for trace in args.inputs:
        sqlite_path = ensure_sqlite(str(trace))
        nvtx, kernels = load_nvtx_and_kernels(sqlite_path)
        configs = defaultdict(lambda: defaultdict(list))
        for record in iter_activity_records(nvtx, kernels):
            if record["duration_ns"] > 0:
                configs[record["cfg_label"]][record["iter_id"]].append(record)
        if not configs:
            parser.error(f"{trace} has no DynamicEmb benchmark kernels")
        gpu = gpu_name(sqlite_path)
        out_dir = args.out_dir or trace.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for config, records in configs.items():
            steps = {i: classify_step(batch) for i, batch in records.items()}
            iteration = (
                args.iteration
                if args.iteration is not None
                else sorted(steps)[len(steps) // 2]
            )
            if iteration not in steps:
                parser.error(f"{trace} has no iteration {iteration} for {config}")
            suffix = (
                ""
                if len(configs) == 1
                else "__" + re.sub(r"[^A-Za-z0-9_.=-]", "_", config)
            )
            plot_config(
                config,
                gpu,
                steps,
                iteration,
                out_dir / f"{trace.stem}{suffix}.sunburst.png",
            )


if __name__ == "__main__":
    main()
