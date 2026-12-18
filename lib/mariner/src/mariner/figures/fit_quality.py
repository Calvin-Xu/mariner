# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Predicted against measured BPB on the main swarm and the frozen held-out set (Figures 6 and 21)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy import stats

from mariner.data import (
    DESIGN_KIND,
    EXPOSURE_ID,
    MAIN_SWARM,
    OBJECTIVES,
    OBSERVATION_ID,
    OUTCOME_PREFIX,
    REPEAT,
    read_table,
    release_runs,
)
from mariner.figures.layout import (
    BAND_ALPHA,
    METHOD_COLORS,
    NEUTRAL,
    OBJECTIVE_TITLES,
    FigureData,
    figure_legend,
    mosaic,
)
from mariner.methods import METHOD_LABELS, Method

PREDICTIONS_TABLE = "fits_model_predictions"
MODEL_IDS = {
    Method.MARINER: "weibull_softplus_unscaled@kappa_floor_link_flat15_nocap",
    Method.OLMIX: "olmix_loglinear_taskwise",
    Method.REGMIX: "lightgbm_regmix",
}
IN_SAMPLE, OUT_OF_FOLD, HELDOUT, BELOW_SWARM = "in_sample", "oof", "heldout", "below_swarm"
SET_TITLES = {
    IN_SAMPLE: "In-sample",
    OUT_OF_FOLD: "Cross-validated",
    HELDOUT: "Held-out set",
    BELOW_SWARM: "Best held-out",
}
# Figure 6 titles its cross-validated column by the runs it scores, as the paper does.
FIT_QUALITY_TITLES = {**SET_TITLES, OUT_OF_FOLD: "Swarm (CV)"}
MEASURED = "measured_bpb"
ZOOM_TINT, ZOOM_EDGE, CONTEXT_COLOR = "#EAF0F8", "#7486A2", "#ADB2BA"


def prediction_sets(root: Path, models: Sequence[Method]) -> dict[tuple[str, str], pd.DataFrame]:
    """One row per scored run or held-out exposure, with its measurement and each model's released prediction."""
    table = read_table(root, PREDICTIONS_TABLE)
    names = {MODEL_IDS[model]: model.value for model in models}
    selected = table[table["model"].isin(names)].assign(model=lambda rows: rows["model"].map(names))
    frames = {}
    for (objective, evaluation), rows in selected.groupby(["objective", "evaluation"]):
        key = EXPOSURE_ID if evaluation == HELDOUT else OBSERVATION_ID
        wide = rows.pivot(index=[key, MEASURED], columns="model", values="predicted_bpb")
        frame = wide[[model.value for model in models]].reset_index(level=MEASURED)
        if frame.isna().any().any() or not frame.index.is_unique:
            raise ValueError(
                f"{PREDICTIONS_TABLE} has missing predictions or inconsistent measurements on {objective}/{evaluation}"
            )
        frames[objective, evaluation] = frame
    return frames


def equality_band(axis: Axes, span: np.ndarray, repeat_sd: float) -> None:
    """Equality and one proportional-repeat standard deviation on either side."""
    axis.fill_between(span, span - repeat_sd, span + repeat_sd, color=NEUTRAL, alpha=BAND_ALPHA, linewidth=0)
    axis.plot(span, span, color=NEUTRAL, linewidth=0.8)


def square_span(frames: Sequence[pd.DataFrame], percentiles: tuple[float, float]) -> np.ndarray:
    """The paper's square window over measurements and all three predictions, padded on both sides."""
    ends = np.percentile(pd.concat(frames).to_numpy(), percentiles)
    return ends + np.array([-0.06, 0.06]) * np.ptp(ends)


def panel_spans(
    frames: dict[tuple[str, str], pd.DataFrame], objective: str, sets: tuple[str, ...], best: float
) -> dict[str, np.ndarray]:
    """The common swarm range, extended in Figure 6 to include the held-out range and its entire zoom window."""
    swarm = square_span([frames[objective, IN_SAMPLE], frames[objective, OUT_OF_FOLD]], (0.5, 99.5))
    if BELOW_SWARM not in sets:
        return {IN_SAMPLE: swarm, OUT_OF_FOLD: swarm}
    heldout = frames[objective, HELDOUT]
    full = square_span([heldout], (0.5, 99.5))
    zoom = square_span([heldout[heldout[MEASURED] < best]], (0, 100))
    margin = 0.02 * np.ptp(full)
    shared = np.array([min(swarm[0], full[0], zoom[0] - margin), max(swarm[1], full[1], zoom[1] + margin)])
    return {OUT_OF_FOLD: shared, HELDOUT: shared, BELOW_SWARM: zoom}


def draw_zoom_context(axis: Axes, others: pd.DataFrame, model: Method, best: float) -> None:
    axis.set_facecolor(ZOOM_TINT)
    axis.scatter(others[MEASURED], others[model], s=8, color=CONTEXT_COLOR, linewidths=0)
    axis.axhline(best, color=ZOOM_EDGE, linestyle=":", linewidth=1)
    axis.axvline(best, color=ZOOM_EDGE, linestyle=":", linewidth=1)


def draw_prediction_grid(root: Path, sets: tuple[str, ...], titles: dict[str, str]) -> FigureData:
    """One row per model, with the same axis ranges across models and the zoom scored on the best held-out mixtures,
    those below the best swarm run."""
    models = tuple(MODEL_IDS)
    frames = prediction_sets(root, models)
    runs = release_runs(root, MAIN_SWARM)
    repeats = runs.loc[runs[DESIGN_KIND] == REPEAT]
    grid = [[f"{model} {obj} {sample}" for obj in OBJECTIVES for sample in sets] for model in models]
    figure, axes = mosaic(grid, columns=len(grid[0]) * 0.85, rows=len(grid), legend_height=0.4)
    points, scores, objectives = [], [], []
    for obj in OBJECTIVES:
        best = frames[obj, OUT_OF_FOLD][MEASURED].min()
        sd = repeats[f"{OUTCOME_PREFIX}{obj}"].std(ddof=1)
        objectives.append({"objective": obj, "best_swarm_bpb": best, "repeat_sd": sd})
        spans = panel_spans(frames, obj, sets, best)
        for sample in sets:
            frame = frames[obj, HELDOUT if sample == BELOW_SWARM else sample]
            scored = frame[frame[MEASURED] < best] if sample == BELOW_SWARM else frame
            if sample != BELOW_SWARM:
                points.append(frame.reset_index().assign(objective=obj, evaluation=sample))
            for model in models:
                axis = axes[f"{model} {obj} {sample}"]
                limits = spans[sample]
                equality_band(axis, limits, sd)
                if sample == HELDOUT:
                    low, high = spans[BELOW_SWARM]
                    axis.add_patch(
                        Rectangle(
                            (low, low),
                            high - low,
                            high - low,
                            facecolor=ZOOM_TINT,
                            edgecolor=ZOOM_EDGE,
                            linewidth=0.8,
                            zorder=0,
                        )
                    )
                if sample == BELOW_SWARM:
                    draw_zoom_context(axis, frame[frame[MEASURED] >= best], model, best)
                axis.scatter(
                    scored[MEASURED], scored[model], s=10, color=METHOD_COLORS[model], linewidths=0, alpha=0.8, zorder=3
                )
                rmse = np.sqrt(np.mean(np.square(scored[model] - scored[MEASURED])))
                rho = stats.spearmanr(scored[MEASURED], scored[model]).statistic
                scores.append(
                    {
                        "objective": obj,
                        "evaluation": sample,
                        "model": model,
                        "n": len(scored),
                        "rmse": rmse,
                        "spearman": rho,
                    }
                )
                title = f"RMSE {rmse:.4f} · Spearman \N{GREEK SMALL LETTER RHO} {rho:.2f}"
                if model == models[0]:
                    title = f"{OBJECTIVE_TITLES[obj]} · {titles[sample]}\n{title}"
                axis.set_title(title)
                axis.set(xlim=limits, ylim=limits, aspect="equal")
                axis.xaxis.set_major_locator(MaxNLocator(4))
                axis.yaxis.set_major_locator(MaxNLocator(4))
                if model == models[-1]:
                    axis.set_xlabel("Measured BPB")
                if obj == OBJECTIVES[0] and sample == sets[0]:
                    axis.set_ylabel(f"{METHOD_LABELS[model]}\nPredicted BPB")
    handles = [
        Line2D([], [], color=NEUTRAL, linewidth=0.8, label="prediction equals measurement"),
        Patch(color=NEUTRAL, alpha=BAND_ALPHA, label="±1 proportional-repeat SD"),
    ]
    if BELOW_SWARM in sets:
        handles.extend(
            [
                Line2D([], [], color=ZOOM_EDGE, linestyle=":", label="best measured swarm run"),
                Patch(facecolor=ZOOM_TINT, edgecolor=ZOOM_EDGE, label="best held-out zoom"),
                Line2D(
                    [], [], color=CONTEXT_COLOR, marker="o", linestyle="none", label="other held-out mixtures in zoom"
                ),
            ]
        )
    figure_legend(figure, handles, columns=len(handles))
    return FigureData(
        figure,
        {
            "points": pd.concat(points, ignore_index=True),
            "scores": pd.DataFrame(scores),
            "objectives": pd.DataFrame(objectives),
        },
    )


def draw_fit_quality(root: Path) -> FigureData:
    """Figure 6. Cross-validated, held-out and best held-out predictions on both objectives."""
    return draw_prediction_grid(root, (OUT_OF_FOLD, HELDOUT, BELOW_SWARM), FIT_QUALITY_TITLES)


def draw_fit_insample(root: Path) -> FigureData:
    """Figure 21. Whole-swarm fits beside the cross-validated predictions on the same runs."""
    return draw_prediction_grid(root, (IN_SAMPLE, OUT_OF_FOLD), SET_TITLES)
