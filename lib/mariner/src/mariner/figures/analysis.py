# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Redraws of the paper's analysis figures: Figures 9, 15 and 17.

- ``fig:domain-repetition`` (Figure 15): the matched proxy's and target's excess loss on FLAN/SciQ and
  FineMath/GSM8K, and the matched-proxy epoch ranges within 1% of the minimum for five bucket-task pairs.
- ``fig:mixture-epochs`` (Figure 9): the epochs of each bucket in MARINER's and Olmix's mixtures for both
  objectives, Olmix's deployed mixtures and its proposals without a cap or KL penalty.
- ``fig:r7`` (Figure 17): each surrogate's cross-validated R^2 against the task's signal-to-noise ratio, with the
  noise ceiling 1 - 1/SNR^2 that run noise sets.

"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from mariner.data import (
    MIXTURE_ID,
    OBJECTIVES,
    OLMIX_CAP,
    PARTITION_TABLE,
    PROPOSAL_OBJECTIVE,
    RELIABILITY_COLLAPSED_SOURCE,
    RELIABILITY_SOURCES,
    RELIABILITY_TABLE,
    SOURCES,
    TASK_ID,
    TRAINED_MARINER,
    TRAINED_OLMIX,
    VALIDATION_TABLE,
    ObjectiveName,
    bucket_names,
    bucket_sources,
    mixture_weights,
    pool_fractions,
    proportional_epochs,
    read_table,
    release_partition,
    reliability_rows,
    require_columns,
)
from mariner.figures.layout import (
    METHOD_COLORS,
    NEUTRAL,
    OBJECTIVE_TITLES,
    SEPARATOR,
    FigureData,
    figure_legend,
    frameless,
    panels,
    source_rows,
    text_color,
)
from mariner.figures.starcoder import epoch_matching
from mariner.methods import METHOD_LABELS, Method

# ---------------------------------------------------------------------------------------------------------------
# Figure 15: the optimal epochs of five bucket-task pairs
# ---------------------------------------------------------------------------------------------------------------


class DomainSweep(NamedTuple):
    """A sweep of Figure 15: its ``domain`` and ``evaluation`` in ``domain_sweeps``, and its panel's title."""

    domain: str
    evaluation: str
    title: str


FLAN = DomainSweep("instruction", "sciq_bpb", "Dolmino FLAN / SciQ")
FINEMATH = DomainSweep("finemath", "gsm8k_bpb", "FineMath-3+ / GSM8K")
STARCODER = DomainSweep("starcoder", "programming_languages_bpb", "StarCoder / Paloma code")
DOMAIN_SWEEPS = (
    FLAN,
    DomainSweep("rcqa", "sciq_bpb", "Dolmino Wikipedia QA / SciQ"),
    DomainSweep("arxiv", "uncheatable/arxiv_computer_science", "arXiv papers / arXiv CS"),
    STARCODER,
    FINEMATH,
)
PAIRED_COLORS = {FLAN: "#0072B2", FINEMATH: "#D55E00"}
PROXY, TARGET = "proxy", "target"
CURVE_STYLES = {
    PROXY: {"marker": "o", "linestyle": "-"},
    TARGET: {"marker": "s", "markerfacecolor": "white", "linestyle": "--"},
}
NEAR_MINIMUM = 0.01


def sweep_rows(sweeps: pd.DataFrame, sweep: DomainSweep, scale: str) -> pd.DataFrame:
    return sweeps[
        (sweeps["domain"] == sweep.domain) & (sweeps["evaluation"] == sweep.evaluation) & (sweeps["scale"] == scale)
    ]


def sweep_curve(rows: pd.DataFrame) -> pd.DataFrame:
    """A sweep's runs as its curve, by share: the domain's share, its materialized epochs and the loss.

    Raises ``ValueError`` when two runs share a share.
    """
    curve = rows.rename(columns={"domain_weight": "share", "domain_epochs": "epochs"})[["share", "epochs", "bpb"]]
    repeated = curve["share"][curve["share"].duplicated()]
    if len(repeated):
        raise ValueError(f"two runs of one sweep train the share {repeated.iloc[0]:g}")
    return curve.sort_values("share", ignore_index=True)


def matched_proxy(sweeps: pd.DataFrame, sweep: DomainSweep) -> pd.DataFrame:
    """The proxy with simulated epoching: its runs that draw a subset of the domain (``subset_seed``), and the web-only
    run at share 0, which the two proxies share when this one has no run of its own there."""
    proxy = sweep_rows(sweeps, sweep, PROXY)
    matched = proxy[proxy["subset_seed"].notna()]
    if not (matched["domain_weight"] == 0.0).any():
        matched = pd.concat([proxy[proxy["domain_weight"] == 0.0], matched])
    return sweep_curve(matched)


def near_minimum_epochs(curve: pd.DataFrame) -> tuple[float, float, float]:
    """The contiguous 1% interval around the lowest measured point, interpolating between adjacent measurements."""
    epochs, loss = curve["epochs"].to_numpy(), curve["bpb"].to_numpy()
    best = int(np.argmin(loss))
    limit = (1 + NEAR_MINIMUM) * loss[best]

    def edge(step: int) -> float:
        i = best
        while 0 <= i + step < len(loss):
            j = i + step
            if loss[j] > limit:
                return float(np.interp(limit, [loss[i], loss[j]], [epochs[i], epochs[j]]))
            i = j
        return float(epochs[i])

    return edge(-1), float(epochs[best]), edge(1)


def domain_repetition_values(root: Path) -> dict[str, pd.DataFrame]:
    """The measured curves, and each matched proxy's near-minimum epoch interval."""
    sweeps = read_table(root, "domain_sweeps")
    proxies = {sweep: matched_proxy(sweeps, sweep) for sweep in DOMAIN_SWEEPS if sweep != STARCODER}
    # The paper places StarCoder's three-subset mean on the common 190M-token pool's epoch grid.
    code = epoch_matching(root).matched.mean()
    proxies[STARCODER] = pd.DataFrame(
        {
            "share": code.index,
            "bpb": code.to_numpy(),
            "epochs": np.interp(code.index, proxies[FLAN]["share"], proxies[FLAN]["epochs"]),
        }
    )
    intervals, curves = [], []
    for sweep in DOMAIN_SWEEPS:
        proxy = proxies[sweep]
        low, best, high = near_minimum_epochs(proxy)
        intervals.append({"domain": sweep.domain, "low": low, "best": best, "high": high})
        curves.append(proxy.assign(domain=sweep.domain, scale=PROXY, excess_bpb=proxy["bpb"] - proxy["bpb"].min()))
        if sweep in PAIRED_COLORS:
            target = sweep_curve(sweep_rows(sweeps, sweep, TARGET))
            curves.append(
                target.assign(domain=sweep.domain, scale=TARGET, excess_bpb=target["bpb"] - target["bpb"].min())
            )
    return {"curves": pd.concat(curves, ignore_index=True), "intervals": pd.DataFrame(intervals)}


def draw_domain_repetition(root: Path) -> FigureData:
    """Figure 15. Excess loss against epochs and the matched-proxy epoch ranges within 1% of minimum loss."""
    values = domain_repetition_values(root)
    curves = values["curves"].set_index(["domain", "scale"]).sort_index()
    intervals = values["intervals"].set_index("domain")
    figure, (loss, strip) = panels(2, legend_width=1.0, legend_height=0.6)
    for sweep, color in PAIRED_COLORS.items():
        for scale, style in CURVE_STYLES.items():
            curve = curves.loc[(sweep.domain, scale), :].sort_values("epochs")
            loss.plot(curve["epochs"], curve["excess_bpb"], color=color, **style)
            if scale == TARGET:
                best = curve.iloc[curve["bpb"].argmin()]
                loss.plot(best["epochs"], 0, "*", color=color, markersize=9)
    loss.set(xlabel="Epochs of FLAN or FineMath", ylabel="Loss above lowest measured (BPB)")
    for row, sweep in enumerate(DOMAIN_SWEEPS):
        color = PAIRED_COLORS.get(sweep, NEUTRAL)
        curve = curves.loc[(sweep.domain, PROXY), :]
        interval = intervals.loc[sweep.domain]
        strip.hlines(row, 0, curve["epochs"].max(), color="0.8", linewidth=0.8)
        strip.plot(curve["epochs"], np.full(len(curve), row), "|", color="0.6")
        strip.hlines(row, interval["low"], interval["high"], color=color, linewidth=4)
        strip.plot(interval["best"], row, "*", color=color, markeredgecolor="white", markeredgewidth=0.5, markersize=9)
    strip.set_yticks(range(len(DOMAIN_SWEEPS)), [sweep.title for sweep in DOMAIN_SWEEPS])
    strip.invert_yaxis()
    strip.set_xlabel("Epochs of the bucket")
    strip.set_title("Matched proxy within 1% of minimum loss")
    for axis in (loss, strip):
        axis.set_xticks([0, 4, 8, 12, 16])
    handles = [
        *(Line2D([], [], color=color, label=sweep.title) for sweep, color in PAIRED_COLORS.items()),
        *(
            Line2D([], [], color=NEUTRAL, label=label, **CURVE_STYLES[scale])
            for scale, label in ((PROXY, "Matched proxy"), (TARGET, "Target"))
        ),
        Line2D([], [], color=NEUTRAL, marker="*", markersize=8, linestyle="none", label="Measured minimum"),
    ]
    figure_legend(figure, handles, columns=3)
    return FigureData(figure, values)


# ---------------------------------------------------------------------------------------------------------------
# Figure 9: the epochs of each bucket in the proposed mixtures
# ---------------------------------------------------------------------------------------------------------------


class EpochColumn(NamedTuple):
    """A column of Figure 9: the objective its mixture was proposed for, its printed name, the mixture, and the
    ``method`` and ``variant`` that ``validation_3e18`` records for the mixture's runs."""

    objective: str
    name: str
    mixture_id: str
    method: Method
    variant: str


# The variants of each column's runs, by objective: MARINER's proposal, Olmix's deployed proposal (cap 4 and the KL
# weight of mariner.data.TRAINED_OLMIX), and Olmix's proposal without a cap or KL penalty, which the Olmix cap and KL
# sweep trained.
COLUMN_VARIANTS = {
    ObjectiveName.UNCHEATABLE: ("lwspu_u_snc_cap06", "olmixq_u_kl0p05_cap04", "olmixq_u_kl0_nocap_cap17"),
    ObjectiveName.OBE_EASY: ("lwspu_t9_snc_cap08", "olmixq_t9_kl0p005_cap04", "olmixq_t9_kl0_nocap_cap17"),
}
UNREGULARIZED_OLMIX = {ObjectiveName.UNCHEATABLE: "mix_522b7ad988b71710", ObjectiveName.OBE_EASY: "mix_d5cbd56954690512"}
EPOCH_COLUMNS = tuple(
    EpochColumn(objective, name, mixture, method, variant)
    for objective in OBJECTIVES
    for name, mixture, method, variant in zip(
        (
            METHOD_LABELS[Method.MARINER],
            f"Olmix, cap {OLMIX_CAP:g}, KL {TRAINED_OLMIX[objective].kl:g}",
            "Olmix, no cap, no KL",
        ),
        (TRAINED_MARINER[objective], TRAINED_OLMIX[objective].mixture_id, UNREGULARIZED_OLMIX[objective]),
        (Method.MARINER, Method.OLMIX, Method.OLMIX),
        COLUMN_VARIANTS[objective],
        strict=True,
    )
)
# Colors and labels show log2 epochs, from 1/8 to 16, around one epoch.
LOG2_EPOCH_RANGE = (-3.0, 4.0)
EPOCH_COLORMAP = "RdBu_r"
EPOCH_TICKS = {-3.0: "≤1/8", -2.0: "1/4", -1.0: "1/2", 0.0: "1", 1.0: "2", 2.0: "4", 3.0: "8", 4.0: "≥16"}
DARK_CELL = 0.3  # a cell whose color lies this far from the center of the scale takes white text
SMALLEST_PRINTED_EPOCHS = 0.1
CELL_HEIGHT = 0.17  # inches per row
HEATMAP_WIDTH = 7.4  # inches
HEATMAP_HEADER = 1.8  # inches above and below the rows: column labels and the color bar
OBJECTIVE_HEADER_RISE = 34.0  # points above the rows: each objective's title, over its columns' labels


def epoch_text(epochs: float) -> str:
    """Epochs as Figure 9 prints them: 0 for a bucket left out, <0.1 below a tenth, one decimal up to ten, and whole
    numbers from ten."""
    if epochs == 0.0:
        return "0"
    if epochs < SMALLEST_PRINTED_EPOCHS:
        return f"<{SMALLEST_PRINTED_EPOCHS:g}"
    if epochs >= 10.0:
        return f"{epochs:.0f}"
    return f"{epochs:.1f}"


def mixture_epochs(
    validation: pd.DataFrame, column: EpochColumn, bucket_ids: tuple[str, ...], per_weight: np.ndarray
) -> np.ndarray:
    """The epochs of each bucket in ``column``'s mixture: weight times epochs per unit weight, over the pool fraction.

    Raises ``ValueError`` unless the mixture's runs share one mixture and record the column's method, objective and
    variant.
    """
    mixture = column.mixture_id
    runs = validation[validation[MIXTURE_ID] == mixture]
    if runs.empty:
        raise ValueError(f"no {VALIDATION_TABLE} run trains {mixture}")
    recorded = set(zip(runs["method"], runs[PROPOSAL_OBJECTIVE], runs["variant"], strict=True))
    if recorded != {(column.method.value, column.objective, column.variant)}:
        raise ValueError(
            f"the runs of {mixture} record (method, proposal objective, variant) {sorted(recorded)}, not"
            f" {(column.method.value, str(column.objective), column.variant)}"
        )
    weights = mixture_weights(runs, bucket_ids, VALIDATION_TABLE)
    fractions = pool_fractions(runs, bucket_ids, VALIDATION_TABLE)
    if not ((weights == weights[0]).all() and (fractions == fractions[0]).all()):
        raise ValueError(f"the runs of {mixture} do not share one mixture")
    return weights[0] * per_weight / fractions[0]


def mixture_epochs_values(root: Path) -> dict[str, pd.DataFrame]:
    """Each column's epochs per bucket, the rows' sources and names, and proportional mixing's epochs."""
    table = read_table(root, PARTITION_TABLE)
    partition = release_partition(root)
    validation = read_table(root, VALIDATION_TABLE)
    require_columns(validation, [MIXTURE_ID, "method", PROPOSAL_OBJECTIVE, "variant"], VALIDATION_TABLE)
    sources = bucket_sources(table)
    names = bucket_names(table)
    order = [bucket for source in SOURCES for bucket in partition.bucket_ids if sources[bucket] == source]
    rows = []
    for column in EPOCH_COLUMNS:
        epochs = pd.Series(
            mixture_epochs(validation, column, partition.bucket_ids, partition.epochs_per_unit_weight),
            index=partition.bucket_ids,
        )
        rows += [
            {
                "objective": str(column.objective),
                "column": column.name,
                MIXTURE_ID: column.mixture_id,
                "bucket_id": bucket,
                "bucket": names[bucket],
                "source": sources[bucket],
                "epochs": float(epochs[bucket]),
            }
            for bucket in order
        ]
    return {
        "epochs": pd.DataFrame(rows),
        "proportional": pd.DataFrame({"bucket_id": partition.bucket_ids, "epochs": proportional_epochs(partition)}),
    }


def draw_mixture_epochs(root: Path) -> FigureData:
    """Figure 9: each bucket's epochs in each proposed mixture, the rows grouped by source; colors and numbers show
    the epochs."""
    values = mixture_epochs_values(root)
    epochs = values["epochs"]
    columns = list(dict.fromkeys(zip(epochs["objective"], epochs["column"], strict=True)))
    grid = epochs.pivot_table(index="bucket_id", columns=["objective", "column"], values="epochs", sort=False)
    grid = grid.loc[list(dict.fromkeys(epochs["bucket_id"])), columns]
    rows = epochs.drop_duplicates("bucket_id").set_index("bucket_id").loc[grid.index]
    matrix = grid.to_numpy(float)
    with np.errstate(divide="ignore"):
        logged = np.clip(np.log2(matrix), *LOG2_EPOCH_RANGE)
    norm = TwoSlopeNorm(vmin=LOG2_EPOCH_RANGE[0], vcenter=0.0, vmax=LOG2_EPOCH_RANGE[1])
    figure = Figure(figsize=(HEATMAP_WIDTH, len(grid) * CELL_HEIGHT + HEATMAP_HEADER), layout="constrained")
    axis = figure.subplots()
    image = axis.imshow(np.ma.masked_where(matrix == 0.0, logged), cmap=EPOCH_COLORMAP, norm=norm, aspect="auto")
    for (row, column), value in np.ndenumerate(matrix):
        color = text_color(float(norm(logged[row, column])), DARK_CELL) if value > 0.0 else "black"
        axis.text(column, row, epoch_text(value), ha="center", va="center", fontsize=6.5, color=color)
    axis.set_xticks(range(len(columns)), [name.replace(", ", "\n") for _, name in columns])
    axis.xaxis.tick_top()
    per_objective = len(columns) // len(OBJECTIVES)
    for index, objective in enumerate(OBJECTIVES):
        axis.annotate(
            OBJECTIVE_TITLES[objective],
            xy=(index * per_objective + (per_objective - 1) / 2, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, OBJECTIVE_HEADER_RISE),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    axis.set_yticks(range(len(grid)), rows["bucket"].tolist())
    axis.tick_params(length=0)
    frameless(axis)
    source_rows(axis, rows["source"])
    for index in range(1, len(OBJECTIVES)):
        axis.axvline(index * per_objective - 0.5, **SEPARATOR)
    colorbar = figure.colorbar(image, ax=axis, location="bottom", shrink=0.6, aspect=40)
    colorbar.set_ticks(list(EPOCH_TICKS), labels=list(EPOCH_TICKS.values()))
    colorbar.set_label("Materialized epochs in the target run (0, uncolored: the bucket is left out)")
    return FigureData(figure, values)


# ---------------------------------------------------------------------------------------------------------------
# Figure 17: cross-validated R^2 against signal-to-noise ratio
# ---------------------------------------------------------------------------------------------------------------

R2_MODELS = (Method.MARINER, Method.OLMIX, Method.REGMIX)
# The OlmoBaseEval Easy components below this SNR, both Basic Skills subtasks, are drawn uncollapsed as well.
UNCOLLAPSED_SNR = 2.0
OLMIX_R2 = f"{Method.OLMIX.value}_r2"
OBE_EASY, UNCHEATABLE = OBJECTIVE_TITLES[ObjectiveName.OBE_EASY], OBJECTIVE_TITLES[ObjectiveName.UNCHEATABLE]
EVALUATION_MARKERS = {OBE_EASY: "o", UNCHEATABLE: "D"}
SNR_TICKS = (1, 2, 5, 10, 20, 40)
CEILING_SNR = (1.0, 45.0)
CEILING_POINTS = 200


def r2_points(root: Path) -> pd.DataFrame:
    """Each plotted task's SNR and each surrogate's cross-validated R^2, 1 - MSE / Var over the swarm; ``labeled`` marks
    the tasks with a negative Olmix R^2, the rule of the paper's caption."""
    reliability = read_table(root, RELIABILITY_TABLE)
    errors = [f"{model.value}_mse" for model in R2_MODELS]
    require_columns(reliability, [TASK_ID, "group", "task", "subtask", "snr", "panel_sd", *errors], RELIABILITY_TABLE)
    tasks = reliability_rows(reliability, RELIABILITY_COLLAPSED_SOURCE)
    tasks = tasks[tasks["group"].notna()]
    components = reliability_rows(reliability, RELIABILITY_SOURCES[ObjectiveName.OBE_EASY])
    uncollapsed = components[components[TASK_ID].notna() & (components["snr"] < UNCOLLAPSED_SNR)]
    uncheatable = reliability_rows(reliability, RELIABILITY_SOURCES[ObjectiveName.UNCHEATABLE])
    uncheatable = uncheatable[uncheatable[TASK_ID].notna()]
    points = pd.concat(
        [
            tasks.assign(evaluation=OBE_EASY, name=tasks["task"]),
            uncollapsed.assign(evaluation=OBE_EASY, name=uncollapsed["task"].str.cat(uncollapsed["subtask"], sep=": ")),
            uncheatable.assign(evaluation=UNCHEATABLE, name=uncheatable["task"]),
        ],
        ignore_index=True,
    )
    repeated = points["name"][points["name"].duplicated()]
    if len(repeated):
        raise ValueError(f"{RELIABILITY_TABLE} names two plotted tasks {repeated.iloc[0]}")
    columns = [f"{model.value}_r2" for model in R2_MODELS]
    for model, column in zip(R2_MODELS, columns, strict=True):
        points[column] = 1.0 - points[f"{model.value}_mse"] / points["panel_sd"] ** 2
    points["labeled"] = points[OLMIX_R2] < 0.0
    return points[["name", "evaluation", "snr", *columns, "labeled"]]


def draw_r2_vs_snr(root: Path) -> FigureData:
    """Figure 17: each surrogate's cross-validated R^2 against the task's SNR, with the noise ceiling 1 - 1/SNR^2."""
    points = r2_points(root)
    columns = [f"{model.value}_r2" for model in R2_MODELS]
    figure, axes = panels(1, legend_width=1.6, legend_height=0.9)
    axis = axes[0]
    axis.vlines(
        points["snr"],
        points[columns].min(axis=1),
        points[columns].max(axis=1),
        color=NEUTRAL,
        linestyles="--",
        linewidth=0.6,
        alpha=0.6,
        zorder=2,
    )
    snr = np.geomspace(*CEILING_SNR, CEILING_POINTS)
    ceiling = pd.DataFrame({"snr": snr, "r2": 1.0 - 1.0 / snr**2})
    axis.plot(ceiling["snr"], ceiling["r2"], color=NEUTRAL, linewidth=1.0, zorder=1)
    for depth, (model, column) in enumerate(reversed(list(zip(R2_MODELS, columns, strict=True)))):
        color = METHOD_COLORS[model]
        for evaluation, marker in EVALUATION_MARKERS.items():
            rows = points[points["evaluation"] == evaluation]
            axis.plot(
                rows["snr"],
                rows[column],
                marker,
                linestyle="none",
                color=color,
                markerfacecolor="white" if model == Method.OLMIX else color,
                markersize=4.5,
                zorder=3 + depth,
            )
    for row in points[points["labeled"]].itertuples():
        axis.annotate(
            row.name,
            xy=(row.snr, getattr(row, OLMIX_R2)),
            xytext=(4, -2),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=6.5,
        )
    axis.set_xscale("log")
    axis.set_xticks(SNR_TICKS, [str(tick) for tick in SNR_TICKS])
    axis.minorticks_off()
    axis.set_xlim(0.9, CEILING_SNR[1])
    axis.set_xlabel("Signal-to-noise ratio: SD over the swarm / SD over proportional repeats")
    axis.set_ylabel("Cross-validated R²")
    axis.set_title("Task predictability against SNR")
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            color=METHOD_COLORS[model],
            markerfacecolor="white" if model == Method.OLMIX else METHOD_COLORS[model],
            label=METHOD_LABELS[model],
        )
        for model in R2_MODELS
    ]
    handles += [
        Line2D([], [], linestyle="none", marker=marker, color=NEUTRAL, label=f"{evaluation} task")
        for evaluation, marker in EVALUATION_MARKERS.items()
    ]
    handles += [
        Line2D([], [], color=NEUTRAL, linestyle="--", linewidth=0.6, label="one task's three surrogates"),
        Line2D([], [], color=NEUTRAL, linewidth=1.0, label="noise ceiling 1 - 1/SNR²"),
    ]
    figure_legend(figure, handles, columns=2)
    return FigureData(figure, {"points": points, "ceiling": ceiling})
