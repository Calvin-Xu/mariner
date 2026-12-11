# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Redraws of the paper's figures on two-phase schedules: Figure 20 (``fig:curricula``) of Section 6.5, and Figures 29
(``fig:a-curricula-sweeps``), 30 (``fig:a-switch-smoothing``) and 31 (``fig:a-ramp-schedules``) of Appendix E.

A two-phase schedule trains a model on one Nemotron-CC/StarCoder mixture for the first 80% of training and on another
for the learning-rate decay. A gain is the programming-languages BPB of a selected single-phase mixture minus that of a
selected two-phase schedule, so a positive gain favors the schedule.

- ``fig:curricula`` (Figure 20) and ``fig:a-curricula-sweeps`` (Figure 29) draw the same values: how much the selected
  single-phase mixture lowers programming-languages BPB from proportional mixing (A, C), and the two-phase gain (B, D).
  A and B follow three matched-compute paths from a 210M-parameter model trained on 1.0B tokens, which add tokens,
  parameters or both, with StarCoder repeated as often as in the target run. C and D draw the 28 blocks of token
  budget and StarCoder pool of the replay sweeps (Figures 25 and 26), whose gains ``starcoder_curricula`` gives; the
  pool at the target's repetition holds the path that adds tokens. A point is the mean over five fresh paired seeds
  where a block trained the cell's model and budget, and the fitted quartic surface of the matched-compute cell
  (``starcoder_curricula_matched_nd``) elsewhere. Dashed lines add the two-phase gain to the single-phase reduction.
  Figure 20 draws gains below zero at zero, as the paper's does, and Figure 29 draws them as measured, with the
  released 95% paired-t intervals.
- ``fig:a-switch-smoothing`` (Figure 30): the change, around an abrupt switch, of the gap between two-phase runs and
  their paired single-phase runs, relative to the gap 64 steps before the switch (A); and the gain in final
  programming-languages BPB of linear ramps over the abrupt switch at the same seed (B), both from sub-tables of
  ``starcoder_transition``. The ramps' widths come from ``starcoder_ramp_designs``.
- ``fig:a-ramp-schedules`` (Figure 31): the StarCoder share of each 2,048-sequence block under the abrupt switch and
  each ramp, as the data loader allocated it (``starcoder_ramp_designs``' per-block counts), for the first data seed,
  as the paper's figure shows one seed; the released runs of the other seeds have the same blocks. Its values also
  hold each run's StarCoder total and the part of it drawn before the decay, at every seed.

Figures 20 and 29 measure reductions from proportional mixing's run in each single-phase sweep of ``starcoder_curves``
at the proportional share, 3.6% StarCoder, the smallest share of a matched-compute cell's sweep. A replay sweep whose
pool holds more StarCoder than that share draws repeats none of it there, so its run and the matched-compute cell's run
at the same model and budget train the same mixture on unrepeated data, and the paper's figure averages the two; the
two smallest pools, which repeat StarCoder at that share, take their own run alone.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from mariner.data import read_table, require_columns
from mariner.figures.layout import (
    CONFIDENCE,
    NEUTRAL,
    FigureData,
    figure_legend,
    flops_label,
    mosaic,
    panel_legend,
    panels,
    scale_colors,
)
from mariner.figures.repetition import replay_sweeps
from mariner.figures.starcoder import CURRICULA_TABLE, CURVES_TABLE, atlas_sweeps, parameters_label, tokens_label
from mariner.optimize import MIXTURE_BLOCK_SIZE

GAIN_SCALE = 1e3  # gains are drawn in 1e-3 BPB
GAIN_LABEL = "Two-phase gain (1e-3 BPB)"
ZERO_STYLE = {"color": NEUTRAL, "linewidth": 0.8, "zorder": 1}

# ---------------------------------------------------------------------------------------------------------------
# Figures 20 and 29: two-phase gains along matched-compute paths and across token budgets and StarCoder pools
# ---------------------------------------------------------------------------------------------------------------

MATCHED_TABLE = "starcoder_curricula_matched_nd"
MATCHED_FAMILY = "matched_nd"  # starcoder_curves' family of the matched-compute cells' single-phase sweeps
TARGET_REPETITION = 1.0  # starcoder_curricula's epoch_multiplier of the pool repeated as often as in the target run
SCALE_KEYS = ["total_parameters", "train_tokens"]  # a model size and token budget, which name a cell, block or sweep
SHARE_TOLERANCE = 1e-12  # every sweep's run at the proportional share records the same share
BLOCK_COLUMNS = {
    "support_id": "support_id",
    "support_order": "support_order",
    "epoch_multiplier": "epoch_multiplier",
    "total_parameters": "total_parameters",
    "materialized_tokens": "train_tokens",
    "starcoder_realized_support_tokens": "support_tokens",
    "pair_count": "pairs",
    "fresh_tied_mean_bpb": "single_phase_bpb",
    "mean_gain_bpb": "gain_bpb",
    "ci95_low": "low_bpb",
    "ci95_high": "high_bpb",
    "holm_positive": "holm_positive",
}
CELL_COLUMNS = {
    "cell_id": "cell_id",
    "track_memberships": "track_memberships",
    "total_parameters": "total_parameters",
    "materialized_tokens": "train_tokens",
    "compute_flops": "compute_flops",
    "fitted_tied_bpb": "single_phase_bpb",
    "fitted_gain_tied_minus_untied_bpb": "gain_bpb",
}
GAIN_PANELS = [["paths_reduction", "paths_gain"], ["pools_reduction", "pools_gain"]]


class ComputePath(StrEnum):
    """The matched-compute paths from the 210M-parameter model at 1.0B tokens, by ``track_memberships``."""

    TOKENS = "increase_d"
    TOKENS_AND_PARAMETERS = "increase_nd"
    PARAMETERS = "increase_n"


class Gains(StrEnum):
    """How a figure draws the two-phase gains: below zero at zero (Figure 20), or as measured with their intervals
    (Figure 29)."""

    FLOORED = "floored"
    MEASURED = "measured"


# The path that adds tokens takes the token budgets' colors of panels C and D, and is drawn last, over the shared start.
PATH_COLORS = {ComputePath.TOKENS_AND_PARAMETERS: "#2A9D8F", ComputePath.PARAMETERS: "#8A9099"}
PATH_ORDER = (ComputePath.PARAMETERS, ComputePath.TOKENS_AND_PARAMETERS, ComputePath.TOKENS)
MARKER_SIZE = 4.5
RING_STYLE = {
    "marker": "o",
    "markersize": 9.5,
    "markerfacecolor": "none",
    "markeredgecolor": "#D62728",
    "markeredgewidth": 1.0,
    "linestyle": "none",
    "zorder": 5,
}
TARGET_POOL_COLOR = "#E8C547"  # the band over panels C and D's pool at the target's repetition
TARGET_POOL_ALPHA = 0.35


def gain_blocks(root: Path) -> pd.DataFrame:
    """The 28 blocks of token budget and StarCoder pool, by pool and then by budget: each one's fresh-seed single-phase
    BPB and two-phase gain, the gain's 95% paired-t interval and whether it stays positive after Holm correction, and
    the pool's S/D (``support_ratio``), its unique StarCoder tokens over the token budget."""
    table = read_table(root, CURRICULA_TABLE)
    require_columns(table, list(BLOCK_COLUMNS), CURRICULA_TABLE)
    blocks = table[list(BLOCK_COLUMNS)].rename(columns=BLOCK_COLUMNS)
    blocks["support_ratio"] = blocks["support_tokens"] / blocks["train_tokens"]
    return blocks.sort_values(["support_order", "train_tokens"], ignore_index=True)


def matched_cells(root: Path) -> pd.DataFrame:
    """The matched-compute cells, with the fitted surface's single-phase BPB and gain, and the paths each lies on.

    Raises ``ValueError`` unless every cell's ``track_memberships`` is a list of known paths.
    """
    table = read_table(root, MATCHED_TABLE)
    require_columns(table, list(CELL_COLUMNS), MATCHED_TABLE)
    cells = table[list(CELL_COLUMNS)].rename(columns=CELL_COLUMNS)
    memberships = []
    for cell in cells.itertuples():
        paths = ast.literal_eval(str(cell.track_memberships))
        if not isinstance(paths, list) or not set(paths) <= set(ComputePath):
            raise ValueError(f"{MATCHED_TABLE} puts {cell.cell_id} on unknown paths: {cell.track_memberships}")
        memberships.append(tuple(ComputePath(path) for path in paths))
    return cells.assign(track_memberships=memberships)


def unique_match(left: pd.DataFrame, right: pd.DataFrame, what: str) -> pd.Series:
    """For each row of ``left``, the index label of the one row of ``right`` with its model size and token budget.

    Raises ``ValueError`` naming ``what`` unless every row of ``left`` matches exactly one row of ``right``.
    """
    labels = right.reset_index(names="match")[["match", *SCALE_KEYS]]
    matched = left[SCALE_KEYS].reset_index(names="row").merge(labels, how="left", on=SCALE_KEYS)
    counts = matched.groupby("row")["match"].count()
    if (counts != 1).any():
        raise ValueError(f"{what}: {int((counts != 1).sum())} of {len(left)} rows do not match exactly one")
    return matched.set_index("row")["match"].loc[left.index]


def with_proportional(root: Path, blocks: pd.DataFrame, cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """``blocks`` and ``cells`` with proportional mixing's BPB at their model and budget (``proportional_bpb``), and
    the proportional share; each block also counts the runs it averages (``proportional_runs``).

    A cell's is the run at the smallest share of its single-phase sweep in ``starcoder_curves``, the proportional share.
    A block's is its replay sweep's run at that share, averaged with the run of the cell at the same model and budget
    when neither repeats StarCoder. Raises ``ValueError`` unless each cell has one sweep, the sweeps share their
    smallest share, each block has one cell and one replay sweep, and each replay sweep has one run at the share.
    """
    curves = read_table(root, CURVES_TABLE)
    require_columns(curves, ["curve_ref", "family", *SCALE_KEYS], CURVES_TABLE)
    family = curves[curves["family"] == MATCHED_FAMILY].set_index("curve_ref")
    refs = unique_match(cells, family, f"the {MATCHED_FAMILY} sweeps of {CURVES_TABLE} against {MATCHED_TABLE}")
    sweeps = atlas_sweeps(root, refs)
    shares = {float(sweeps[ref].shares[0]) for ref in refs}
    if len(shares) != 1:
        raise ValueError(f"the {MATCHED_FAMILY} sweeps of {CURVES_TABLE} start at {len(shares)} shares, not one")
    (share,) = shares
    cells = cells.assign(
        proportional_bpb=[float(sweeps[ref].bpb[0]) for ref in refs],
        proportional_epochs=[share * sweeps[ref].starcoder_epochs_at_p1 for ref in refs],
    )
    block_cells = cells.loc[unique_match(blocks, cells, f"the blocks of {CURRICULA_TABLE} against {MATCHED_TABLE}")]
    cell_bpb, cell_epochs = (
        block_cells["proportional_bpb"].to_numpy(float),
        block_cells["proportional_epochs"].to_numpy(float),
    )
    replays = {(replay.support_id, replay.sweep.train_tokens): replay.sweep for replay in replay_sweeps(root)}
    keys = zip(blocks["support_id"].astype(str), blocks["train_tokens"].astype(float), strict=True)
    proportional, runs = [], []
    for (support, tokens), bpb_at_cell, epochs_at_cell in zip(keys, cell_bpb, cell_epochs, strict=True):
        sweep = replays[support, tokens]
        at_share = np.flatnonzero(np.isclose(sweep.shares, share, rtol=0, atol=SHARE_TOLERANCE))
        if len(at_share) != 1:
            raise ValueError(f"the replay sweep {sweep.name} has {len(at_share)} runs at the proportional share")
        bpb = [float(sweep.bpb[at_share[0]])]
        if share * sweep.starcoder_epochs_at_p1 <= 1 and epochs_at_cell <= 1:
            bpb.append(float(bpb_at_cell))
        proportional.append(float(np.mean(bpb)))
        runs.append(len(bpb))
    blocks = blocks.assign(proportional_bpb=proportional, proportional_runs=runs)
    return blocks, cells.drop(columns="proportional_epochs"), share


def path_points(blocks: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Each path's points by compute. Where a block trained the cell's model and budget with StarCoder at the target's
    repetition, the point is that block's fresh-seed means (``measured``); elsewhere it is the cell's fitted surface,
    which has no interval and no test."""
    target = blocks[blocks["epoch_multiplier"] == TARGET_REPETITION]
    if target.duplicated(SCALE_KEYS).any():
        raise ValueError(f"{CURRICULA_TABLE} repeats a model and budget among its blocks at the target's repetition")
    measured = ["proportional_bpb", "single_phase_bpb", "gain_bpb", "low_bpb", "high_bpb", "holm_positive", "pairs"]
    points = cells.merge(
        target[[*SCALE_KEYS, *measured]], how="left", on=SCALE_KEYS, suffixes=("_fitted", ""), indicator="measured"
    )
    points["measured"] = points["measured"] == "both"
    for column in ("proportional_bpb", "single_phase_bpb", "gain_bpb"):
        points[column] = points[column].where(points["measured"], points[f"{column}_fitted"])
    points["holm_positive"] = points["holm_positive"].eq(True)  # a fitted surface has no test
    points = points.explode("track_memberships").rename(columns={"track_memberships": "path"})
    points["path"] = points["path"].map(str)
    columns = ["path", "cell_id", "compute_flops", "total_parameters", "train_tokens", "measured", *measured]
    return points[columns].sort_values(["path", "compute_flops"], ignore_index=True)


def support_ratio_label(ratio: float) -> str:
    """A pool's S/D as a percentage to two significant digits, or >100% for a pool larger than the token budget."""
    return ">100%" if ratio > 1 else f"{100 * ratio:.2g}%"


def with_gains(points: pd.DataFrame, gains: Gains) -> pd.DataFrame:
    """``points`` with their reduction from proportional mixing, the gain as drawn, and the reduction to the two-phase
    schedule: the reduction plus the drawn gain."""
    drawn = points["gain_bpb"].clip(lower=0.0) if gains is Gains.FLOORED else points["gain_bpb"]
    reduction = points["proportional_bpb"] - points["single_phase_bpb"]
    return points.assign(reduction_bpb=reduction, drawn_gain_bpb=drawn, two_phase_reduction_bpb=reduction + drawn)


def two_phase_values(root: Path, gains: Gains) -> dict[str, pd.DataFrame]:
    """The blocks and the paths' points as Figures 20 and 29 draw them, and the proportional share.

    Each pool's S/D label rounds its median over the four budgets, across which the pools' S/D differ by under 0.3%.
    """
    blocks, cells, share = with_proportional(root, gain_blocks(root), matched_cells(root))
    labels = blocks.groupby("support_id")["support_ratio"].median().map(support_ratio_label)
    blocks = with_gains(blocks.assign(support_label=blocks["support_id"].map(labels)), gains)
    paths = with_gains(path_points(blocks, cells), gains)
    return {"blocks": blocks, "paths": paths, "proportional": pd.DataFrame({"share": [share]})}


def draw_points(
    axis: Axes,
    x: Sequence[float],
    y: Sequence[float],
    colors: Sequence[tuple[float, ...] | str],
    filled: Sequence[bool] | None,
    linestyle: str = "-",
) -> None:
    """A line through the points, each segment in its end point's color, and, unless ``filled`` is None, a marker at
    each point: filled for a fresh-seed mean, hollow for a fitted surface."""
    positions, values = np.asarray(x, float), np.asarray(y, float)
    for end in range(1, len(positions)):
        segment = slice(end - 1, end + 1)
        axis.plot(positions[segment], values[segment], color=colors[end], linestyle=linestyle, zorder=3)
    if filled is None:
        return
    for position, value, color, fill in zip(positions, values, colors, filled, strict=True):
        face = color if fill else "white"
        axis.plot([position], [value], "o", color=color, markerfacecolor=face, markersize=MARKER_SIZE, zorder=4)


def draw_tests(
    axis: Axes, x: Sequence[float], rows: pd.DataFrame, colors: Sequence[tuple[float, ...] | str], gains: Gains
) -> None:
    """A ring at each gain that stays positive after Holm correction, and, where gains are drawn as measured, each
    fresh-seed gain's 95% paired-t interval (a fitted gain has none)."""
    positions = np.asarray(x, float)
    gain = rows["drawn_gain_bpb"].to_numpy(float) * GAIN_SCALE
    positive = rows["holm_positive"].to_numpy(bool)
    axis.plot(positions[positive], gain[positive], **RING_STYLE)
    if gains is Gains.FLOORED:
        return
    low, high = rows["low_bpb"].to_numpy(float) * GAIN_SCALE, rows["high_bpb"].to_numpy(float) * GAIN_SCALE
    for position, bottom, top, color in zip(positions, low, high, colors, strict=True):
        axis.plot([position, position], [bottom, top], color=color, linewidth=0.9, zorder=2)


def budget_handle(colors: Sequence[tuple[float, ...] | str], linestyle: str = "-") -> tuple[Line2D, ...]:
    """A legend handle of one short line per token budget's color, for the path that adds tokens."""
    return tuple(Line2D([], [], color=color, linestyle=linestyle) for color in colors)


def draw_two_phase_gains(root: Path, gains: Gains) -> FigureData:
    """Figures 20 and 29: the reductions from proportional mixing (A, C) and the two-phase gains (B, D) along three
    matched-compute paths (A, B) and across the replay sweeps' token budgets and StarCoder pools (C, D)."""
    values = two_phase_values(root, gains)
    blocks, paths = values["blocks"], values["paths"]
    budgets = np.sort(blocks["train_tokens"].unique())
    budget_colors = dict(zip(budgets, scale_colors(len(budgets)), strict=True))
    figure, axes = mosaic(GAIN_PANELS, columns=2, rows=2, legend_height=1.7)
    axes["pools_gain"].sharey(axes["paths_gain"])
    path_reduction, path_gain = axes["paths_reduction"], axes["paths_gain"]
    for path in PATH_ORDER:
        rows = paths[paths["path"] == path]
        if path is ComputePath.TOKENS:
            colors = [budget_colors[tokens] for tokens in rows["train_tokens"]]
        else:
            colors = [PATH_COLORS[path]] * len(rows)
        compute, filled = rows["compute_flops"], rows["measured"]
        draw_points(path_reduction, compute, rows["reduction_bpb"], colors, filled)
        draw_points(path_gain, compute, rows["drawn_gain_bpb"] * GAIN_SCALE, colors, filled)
        draw_tests(path_gain, compute, rows, colors, gains)
        if path is ComputePath.TOKENS:
            draw_points(path_reduction, compute, rows["two_phase_reduction_bpb"], colors, None, linestyle="--")
    start = paths.sort_values("compute_flops").iloc[0]
    rungs = np.sort(paths.loc[paths["path"] == ComputePath.TOKENS, "compute_flops"].unique())
    path_labels = {
        ComputePath.TOKENS: f"adding tokens, at {parameters_label(start['total_parameters'])} parameters",
        ComputePath.PARAMETERS: f"adding parameters, at {tokens_label(start['train_tokens'])} tokens",
        ComputePath.TOKENS_AND_PARAMETERS: "adding tokens and parameters",
    }
    for axis in (path_reduction, path_gain):
        axis.set_xscale("log")
        axis.set_xticks(rungs, [flops_label(compute) for compute in rungs])
        axis.minorticks_off()
        axis.set_xlabel("Training compute (FLOPs)")
    path_reduction.set_title("A. Reduction from proportional mixing, by path")
    path_gain.set_title("B. Two-phase gain, by path")
    colors = list(budget_colors.values())
    handles = [budget_handle(colors), *(Line2D([], [], color=PATH_COLORS[path]) for path in PATH_ORDER[:2])]
    labels = [path_labels[ComputePath.TOKENS], *(path_labels[path] for path in PATH_ORDER[:2])]
    handles += [Line2D([], [], color=NEUTRAL), budget_handle(colors, "--")]
    labels += ["solid: to the best single-phase mixture", "dashed: to the best two-phase schedule"]
    tuples = {tuple: HandlerTuple(ndivide=None, pad=0)}
    panel_legend(path_reduction, handles, labels=labels, handler_map=tuples, handlelength=3.0)
    pairs = ", ".join(str(int(count)) for count in blocks["pairs"].unique())
    if gains is Gains.FLOORED:
        note = "a gain below zero is drawn at zero"
    else:
        note = f"bars: {CONFIDENCE:.0%} paired-t intervals over {pairs} fresh pairs"
    panel_legend(
        path_gain,
        [
            Line2D([], [], color=NEUTRAL, marker="o", linestyle="none", label=f"mean over {pairs} fresh paired seeds"),
            Line2D(
                [], [], color=NEUTRAL, marker="o", markerfacecolor="white", linestyle="none", label="fitted loss surface"
            ),
            Line2D([], [], **RING_STYLE, label=f"positive after Holm correction over the {len(blocks)} blocks"),
            Line2D([], [], linestyle="none", label=note),
        ],
    )
    pools = blocks.drop_duplicates("support_id").sort_values("support_order")
    positions = {support: float(position) for position, support in enumerate(pools["support_id"])}
    pool_reduction, pool_gain = axes["pools_reduction"], axes["pools_gain"]
    for budget, color in budget_colors.items():
        rows = blocks[blocks["train_tokens"] == budget].sort_values("support_order")
        x, colors = rows["support_id"].map(positions), [color] * len(rows)
        draw_points(pool_reduction, x, rows["reduction_bpb"], colors, [True] * len(rows))
        draw_points(pool_gain, x, rows["drawn_gain_bpb"] * GAIN_SCALE, colors, [True] * len(rows))
        draw_tests(pool_gain, x, rows, colors, gains)
    longest = blocks[blocks["train_tokens"] == budgets[-1]].sort_values("support_order")
    longest_color = budget_colors[budgets[-1]]
    x = longest["support_id"].map(positions)
    draw_points(pool_reduction, x, longest["two_phase_reduction_bpb"], [longest_color] * len(x), None, linestyle="--")
    target = pools[pools["epoch_multiplier"] == TARGET_REPETITION].iloc[0]
    for axis in (pool_reduction, pool_gain):
        center = positions[target["support_id"]]
        axis.axvspan(center - 0.3, center + 0.3, color=TARGET_POOL_COLOR, alpha=TARGET_POOL_ALPHA, linewidth=0, zorder=0)
        axis.set_xticks(list(positions.values()), pools["support_label"].tolist(), fontsize=7)
        axis.set_xlabel("Unique StarCoder tokens / training tokens, S/D")
    pool_reduction.set_title("C. Reduction from proportional mixing, by pool")
    pool_gain.set_title("D. Two-phase gain, by pool")
    handles = [
        Line2D([], [], color=color, marker="o", markersize=MARKER_SIZE, label=f"D = {tokens_label(budget)} tokens")
        for budget, color in budget_colors.items()
    ]
    handles += [
        Line2D([], [], color=longest_color, linestyle="--", label=f"D = {tokens_label(budgets[-1])}, two-phase"),
        Patch(
            color=TARGET_POOL_COLOR,
            alpha=TARGET_POOL_ALPHA,
            linewidth=0,
            label=f"S/D = {target['support_label']}: the runs adding tokens in A and B",
        ),
    ]
    figure_legend(figure, handles, columns=3)
    for axis in (path_reduction, pool_reduction):
        axis.set_ylabel("BPB reduction")
    for axis in (path_gain, pool_gain):
        axis.set_ylabel(GAIN_LABEL)
        axis.axhline(0.0, **ZERO_STYLE)
    return FigureData(figure, values)


def draw_curricula(root: Path) -> FigureData:
    """Figure 20: the reductions from proportional mixing and the two-phase gains along three matched-compute paths
    (A, B) and across token budgets and StarCoder pools (C, D), with gains below zero drawn at zero."""
    return draw_two_phase_gains(root, Gains.FLOORED)


def draw_curricula_measured(root: Path) -> FigureData:
    """Figure 29: Figure 20's panels with the two-phase gains as measured, below zero included, and their 95% paired-t
    intervals."""
    return draw_two_phase_gains(root, Gains.MEASURED)


# ---------------------------------------------------------------------------------------------------------------
# Figures 30 and 31: the switch between the phases, abrupt or ramped
# ---------------------------------------------------------------------------------------------------------------

TRANSITION_TABLE = "starcoder_transition"
SUB_TABLE = "table"  # starcoder_transition's column naming each row's sub-table
RAMP_TABLE = "starcoder_ramp_designs"
# Panel A's switch: from 0.02 to 0.82 StarCoder at the decay onset, at the target run's repetition, against the paired
# single-phase runs of the average mixture (0.18 StarCoder).
SWITCH_ARM = "p3_vs_p4_m100a"
SWITCH_LAGS = (-256, 1_500)  # the steps after the switch that panel A shows
SWITCH_COLUMNS = ["arm", "label", "p0", "p1", "lr_state", "switch_step", "n"]
GAP_COLUMNS = ["arm", "metric", "step", "lag", "n", "double_diff", "ci", "baseline_step"]
NOTE = "note"  # starcoder_transition's column that marks an offline row as a within-run change, not a paired gap
GAIN_COLUMNS = ["arm", "n", "pl_gain_over_october_abrupt", "pl_gain_ci_low", "pl_gain_ci_high", "ramp_worse_in"]
METRIC_LABELS = {"PL": "programming-languages", "C4": "C4"}
METRIC_COLORS = {"PL": "#1F6FB2", "C4": "#D9622B"}
INTERVAL_STYLE = {"marker": "o", "markersize": 3.5, "capsize": 2, "elinewidth": 0.9, "zorder": 4}
RAMP_COLUMNS = [
    "arm",
    "ramp_width",
    "data_seed",
    "stage",
    "start_step",
    "total_steps",
    "boundary_step",
    "steps_per_block",
    "starcoder_block_sequences",
    "starcoder_stage_sequences",
]
RAMP_WINDOW = (0.685, 0.915)  # the fractions of training that Figure 31 shows, around the decay at 0.8


def transition_rows(transition: pd.DataFrame, name: str, columns: list[str]) -> pd.DataFrame:
    """The ``columns`` of ``starcoder_transition``'s sub-table ``name``, whose other sub-tables' columns are empty,
    with the table's index.

    Raises ``ValueError`` when no row belongs to ``name`` or the sub-table leaves a column of ``columns`` empty.
    """
    require_columns(transition, [SUB_TABLE], TRANSITION_TABLE)
    rows = transition[transition[SUB_TABLE] == name].dropna(axis=1, how="all")
    if rows.empty:
        raise ValueError(f"{TRANSITION_TABLE} has no sub-table {name}")
    require_columns(rows, columns, f"{TRANSITION_TABLE} {name}")
    return rows[columns]


def unique_row(rows: pd.DataFrame, what: str) -> pd.Series:
    """The one distinct row of ``rows``; raises ``ValueError`` naming ``what`` when they differ or there are none."""
    distinct = rows.drop_duplicates()
    if len(distinct) != 1:
        raise ValueError(f"{what} has {len(distinct)} distinct settings, not one")
    return distinct.iloc[0]


def switch_values(transition: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Panel A: the traced switch's settings, and the change of its gaps at each step after the switch.

    Raises ``ValueError`` unless the offline gaps share one pair count and one baseline step and lie at the steps
    after the arm's switch.
    """
    settings = transition_rows(transition, "eval_double_differences", SWITCH_COLUMNS)
    switch = unique_row(settings[settings["arm"] == SWITCH_ARM], f"the switch {SWITCH_ARM}")
    gaps = transition_rows(transition, "switch_window_offline_double_differences", GAP_COLUMNS)
    # A noted row is a within-run change of another arm, not a paired gap; a table without notes leaves every row in.
    noted = transition[NOTE].notna() if NOTE in transition.columns else pd.Series(False, index=transition.index)
    gaps = gaps[(gaps["arm"] == SWITCH_ARM) & gaps["lag"].between(*SWITCH_LAGS) & ~noted.loc[gaps.index]]
    shared = unique_row(gaps[["n", "baseline_step"]], f"the offline gaps of {SWITCH_ARM}")
    if not ((gaps["step"] - gaps["lag"]) == switch["switch_step"]).all():
        raise ValueError(f"the offline gaps of {SWITCH_ARM} are not placed after its switch at {switch['switch_step']}")
    row = {
        "arm": SWITCH_ARM,
        "label": switch["label"],
        "p0": switch["p0"],
        "p1": switch["p1"],
        "lr_state": switch["lr_state"],
        "pairs": int(shared["n"]),
        "switch_step": switch["switch_step"],
        "baseline_step": shared["baseline_step"],
    }
    renamed = gaps.rename(columns={"double_diff": "gap_change_bpb", "ci": "half_width_bpb"})
    columns = ["metric", "lag", "step", "gap_change_bpb", "half_width_bpb"]
    return {"switch": pd.DataFrame([row]), "gaps": renamed[columns].sort_values(["metric", "lag"], ignore_index=True)}


def ramp_designs(root: Path, columns: list[str]) -> pd.DataFrame:
    """The ``columns`` of ``starcoder_ramp_designs``, one row per stage of each switch run."""
    designs = read_table(root, RAMP_TABLE)
    require_columns(designs, columns, RAMP_TABLE)
    return designs[columns]


def ramp_gains(transition: pd.DataFrame, designs: pd.DataFrame) -> pd.DataFrame:
    """Panel B: each ramp's gain in final programming-languages BPB over the abrupt switch at the same seed, with its
    released 95% paired-t interval and the number of seeds in which the ramp was worse, by ramp width."""
    gains = transition_rows(transition, "ramp_gains_over_october_abrupt", GAIN_COLUMNS)
    widths = designs.drop_duplicates("arm").set_index("arm")["ramp_width"]
    unknown = sorted(set(gains["arm"]) - set(widths.index))
    if unknown:
        raise ValueError(f"{RAMP_TABLE} has no ramp width for {', '.join(unknown)}")
    table = gains.assign(width=gains["arm"].map(widths)).rename(
        columns={
            "n": "pairs",
            "pl_gain_over_october_abrupt": "gain_bpb",
            "pl_gain_ci_low": "low_bpb",
            "pl_gain_ci_high": "high_bpb",
            "ramp_worse_in": "worse_in",
        }
    )
    table = table.astype({"pairs": int, "worse_in": int})  # counts, which the sub-table's shared columns hold as floats
    return table[["arm", "width", "pairs", "gain_bpb", "low_bpb", "high_bpb", "worse_in"]].sort_values(
        "width", ignore_index=True
    )


def draw_switch_smoothing(root: Path) -> FigureData:
    """Figure 30: the change of the paired gaps around an abrupt switch (A), and the gains of linear ramps over the
    abrupt switch (B)."""
    transition = read_table(root, TRANSITION_TABLE)
    values = switch_values(transition)
    values["ramp_gains"] = ramp_gains(transition, ramp_designs(root, ["arm", "ramp_width"]))
    switch, ramps = values["switch"].iloc[0], values["ramp_gains"]
    figure, axes = panels(2, legend_height=0.7)
    gap_axis, ramp_axis = axes
    handles = []
    for metric in METRIC_LABELS:
        rows, color = values["gaps"][values["gaps"]["metric"] == metric], METRIC_COLORS[metric]
        gap_axis.errorbar(
            rows["lag"], rows["gap_change_bpb"], yerr=rows["half_width_bpb"], color=color, **INTERVAL_STYLE
        )
        handles.append(Line2D([], [], color=color, marker="o", markersize=3.5, label=f"{METRIC_LABELS[metric]} BPB"))
    gap_axis.axvline(0.0, color=NEUTRAL, linestyle=":", linewidth=0.8, zorder=1)
    note = (
        f"relative to the gap at step {switch['baseline_step']:,.0f};"
        f" bars: {CONFIDENCE:.0%} paired-t over {int(switch['pairs'])} seeds"
    )
    panel_legend(gap_axis, [*handles, Line2D([], [], linestyle="none", label=note)])
    gap_axis.set_xlabel("Steps after the switch")
    gap_axis.set_ylabel("Change in the paired gap (BPB)")
    shares = f"{switch['p0']:g} to {switch['p1']:g}"
    gap_axis.set_title(f"A. StarCoder {shares} at step {switch['switch_step']:,.0f} ({switch['lr_state']})")
    positions = np.arange(len(ramps) + 1, dtype=float)
    gain = ramps["gain_bpb"].to_numpy(float) * GAIN_SCALE
    error = np.vstack(
        [gain - ramps["low_bpb"].to_numpy(float) * GAIN_SCALE, ramps["high_bpb"].to_numpy(float) * GAIN_SCALE - gain]
    )
    ramp_axis.plot([positions[0]], [0.0], "o", color="black", markerfacecolor="white", markersize=5, zorder=4)
    ramp_axis.errorbar(positions[1:], gain, yerr=error, color="black", linestyle="none", **INTERVAL_STYLE)
    ramp_axis.set_xticks(positions, ["abrupt", *(f"{width:,.0f}" for width in ramps["width"])])
    ramp_axis.set_xlabel("Ramp width (steps)")
    ramp_axis.set_ylabel("Gain over the abrupt switch (1e-3 BPB)")
    ramp_axis.set_title("B. Linear ramps in place of the switch")
    seeds = ", ".join(map(str, ramps["pairs"].unique()))
    panel_legend(
        ramp_axis,
        [
            Line2D(
                [],
                [],
                color="black",
                marker="o",
                linestyle="none",
                label=f"mean gain; bars: {CONFIDENCE:.0%} paired-t over {seeds} paired seeds",
            ),
            Line2D([], [], color="black", marker="o", markerfacecolor="white", linestyle="none", label="abrupt switch"),
        ],
    )
    for axis in axes:
        axis.axhline(0.0, **ZERO_STYLE)
    return FigureData(figure, values)


def ramp_values(designs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The first data seed's schedules, stage by stage with the StarCoder share of each block, every run's StarCoder
    total and the part of it before the decay, and the runs' shared length, decay start and block length.

    Raises ``ValueError`` unless the runs share one length, decay start and block length, and no stage spans the
    decay start.
    """
    shared = unique_row(designs[["total_steps", "boundary_step", "steps_per_block"]], RAMP_TABLE)
    total, decay = int(shared["total_steps"]), int(shared["boundary_step"])
    stages = designs.sort_values(["data_seed", "arm", "stage"], ignore_index=True)
    following = stages.groupby(["data_seed", "arm"])["start_step"].shift(-1)
    stages["end_step"] = following.fillna(total).astype(int)
    if ((stages["start_step"] < decay) & (stages["end_step"] > decay)).any():
        raise ValueError(f"a stage of {RAMP_TABLE} spans the decay start at step {decay}")
    stages["before_decay"] = stages["starcoder_stage_sequences"].where(stages["end_step"] <= decay, 0)
    totals = (
        stages.groupby(["data_seed", "arm"], sort=False)
        .agg(
            ramp_width=("ramp_width", "first"),
            starcoder_sequences=("starcoder_stage_sequences", "sum"),
            before_decay=("before_decay", "sum"),
        )
        .reset_index()
    )
    seed = int(stages["data_seed"].min())
    schedules = stages[stages["data_seed"] == seed].assign(
        share=lambda rows: rows["starcoder_block_sequences"] / MIXTURE_BLOCK_SIZE
    )
    columns = ["arm", "ramp_width", "stage", "start_step", "end_step", "starcoder_block_sequences", "share"]
    training = {
        "data_seed": seed,
        "total_steps": total,
        "decay_step": decay,
        "steps_per_block": int(shared["steps_per_block"]),
    }
    return {
        "schedules": schedules[columns].reset_index(drop=True),
        "totals": totals,
        "training": pd.DataFrame([training]),
    }


def ramp_label(width: float) -> str:
    return "abrupt switch" if math.isnan(width) else f"{width:,.0f}-step ramp"


def draw_ramp_schedules(root: Path) -> FigureData:
    """Figure 31: the StarCoder share of each 2,048-sequence block, as the data loader allocated it, under the abrupt
    switch and the linear ramps, around the start of the learning-rate decay."""
    values = ramp_values(ramp_designs(root, RAMP_COLUMNS))
    schedules, training = values["schedules"], values["training"].iloc[0]
    seed, total = int(training["data_seed"]), int(training["total_steps"])
    totals = values["totals"][values["totals"]["data_seed"] == seed].set_index("arm")
    figure, axes = mosaic([["ramps", "ramps"]], columns=2, rows=1, legend_height=1.2)
    axis = axes["ramps"]
    arms = schedules.drop_duplicates("arm").sort_values("ramp_width", na_position="first")
    colors = ["black", *scale_colors(len(arms) - 1)]
    handles = []
    for (arm, width), color in zip(arms[["arm", "ramp_width"]].itertuples(index=False), colors, strict=True):
        rows = schedules[schedules["arm"] == arm].sort_values("stage")
        steps = np.append(rows["start_step"].to_numpy(), total)
        shares = np.append(rows["share"].to_numpy(), rows["share"].iloc[-1])
        axis.plot(steps, shares, drawstyle="steps-post", color=color, linewidth=1.1)
        run = totals.loc[arm]
        before, everything = int(run["before_decay"]), int(run["starcoder_sequences"])
        label = f"{ramp_label(width)}: {before:,} of its {everything:,} StarCoder sequences before the decay"
        handles.append(Line2D([], [], color=color, label=label))
    axis.axvline(training["decay_step"], color=NEUTRAL, linestyle="--", linewidth=0.8, zorder=1)
    handles.append(
        Line2D([], [], color=NEUTRAL, linestyle="--", linewidth=0.8, label="start of the learning-rate decay")
    )
    axis.set_xlim(RAMP_WINDOW[0] * total, RAMP_WINDOW[1] * total)
    axis.set_ylim(0.0, None)
    top = axis.secondary_xaxis(
        "top", functions=(lambda step: 100 * np.asarray(step) / total, lambda percent: np.asarray(percent) * total / 100)
    )
    top.set_xlabel("Share of training (%)")
    axis.set_xlabel("Training step")
    axis.set_ylabel("StarCoder share of the block")
    block = f"{MIXTURE_BLOCK_SIZE:,}-sequence block ({int(training['steps_per_block'])} steps)"
    axis.set_title(f"StarCoder per {block} as the data loader allocated it, data seed {seed}")
    figure_legend(figure, handles, columns=1)
    return FigureData(figure, values)
