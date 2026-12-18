# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mariner.cli import INPUT_ERROR_STATUS, PREDICTION_TOLERANCE, main
from mariner.data import (
    BUCKET_ID,
    COMMON_CRAWL,
    DOLMA3,
    DOLMINO,
    EXPOSURE_ID,
    FIGURES_INDEX,
    MAIN_SWARM,
    MANIFEST,
    OBJECTIVES,
    RELIABILITY_SOURCES,
    RUN_LABEL,
    objective_from_tasks,
    read_table,
    release_anchors,
    release_swarm,
    release_tasks,
    released_olmix_laws,
    trained_counts,
)
from mariner.figures import FIGURES, write_figure, write_figures
from mariner.figures.analysis import (
    FINEMATH,
    FLAN,
    PROXY,
    TARGET,
    epoch_text,
    matched_proxy,
)
from mariner.figures.epochs import Track
from mariner.figures.pipeline import ALL_TASKS, fit_scaling_law, scaling_values
from mariner.figures.repetition import replay_sweeps
from mariner.figures.schedules import (
    MATCHED_TABLE,
    SWITCH_ARM,
    TARGET_REPETITION,
    TRANSITION_TABLE,
    ComputePath,
    switch_values,
    transition_rows,
)
from mariner.figures.starcoder import (
    CURRICULA_TABLE,
    EPOCH_MATCHING_BPB,
    EPOCH_MATCHING_TABLE,
    StarcoderSweep,
    epoch_matching,
    parameters_label,
)
from mariner.figures.surrogate import TRAINER_SEEDS
from mariner.figures.swarm import holm
from mariner.fit import fit_objective
from mariner.methods import Method
from mariner.olmix import fit_log_linear
from mariner.optimize import MIXTURE_BLOCK_SIZE
from mariner.tables import REPEATED_SCALE, Statistic, scaling_main_table

# figures_tables.csv marks configuration constants and the two-phase data the release omits among a figure's configs.
INDEX_MARKERS = {"constant", "deferred"}
TERMS = "fig:mariner-terms"  # the one figure that reads no table: mariner.model's terms at the paper's values
# Figure 3's inset tables print each sweep's training FLOPs and fitted optimum in materialized StarCoder epochs, by
# path and scale; the paths match compute at each scale (its caption, sections/simulated_epoching.tex:36: "Compute is
# matched within 3\% across columns").
PRINTED_FLOPS = ["8.8e+17", "1.7e+18", "3.4e+18", "6.5e+18"]
PRINTED_OPTIMUM_EPOCHS = {
    Track.FIXED_TOKENS: [8.8, 8.3, 8.0, 7.7],
    Track.FIXED_PARAMETERS: [8.8, 11.1, 14.0, 17.5],
    Track.FIXED_TPP: [9.2, 9.7, 10.9, 12.5],
}
COMPUTE_MATCH = 0.03
# And each path's optimum-share law, p* = coefficient (q / q0)^exponent with q0 its smallest scale to three digits.
PRINTED_SHARE_LAWS = {
    Track.FIXED_TOKENS: (0.332, -0.078),
    Track.FIXED_PARAMETERS: (0.335, 0.338),
    Track.FIXED_TPP: (0.340, 0.326),
}
# Figure 5's harm legend: each threshold's activation, e^tau - 1 epochs, to two significant digits.
PRINTED_ACTIVATIONS = {1.0: "1.7", 2.0: "6.4", 3.0: "19"}
SOFTPLUS_AT_ZERO = math.log(2.0)
# The plotted curve, linearly interpolated between its 1,500 log-spaced epochs, at an activation (measured 1.7e-6).
HARM_CURVE_TOLERANCE = 1e-5
# BPB by which the 1.00B-token sweep falls from its smallest share (sections/surrogate_properties.tex:23).
LOWEST_COMPUTE_DIP = 0.22
# The dataset recomputes the ladder's Uncheatable aggregate from its components, up to 7.7e-8 BPB from the means the
# paper fitted, which moves the fitted laws by up to 3.1e-7 (measured); the module's fit of the paper's own means gives
# the released laws exactly. The OlmoBaseEval Easy laws match the released ones within 4.4e-9 (measured).
LAW_TOLERANCE = 1e-6
# Figures 1 and 10's compute multiples of MARINER over Olmix and over proportional mixing at 3e18, 2e19, 3e20 and 1e21
# FLOPs: Uncheatable (Figure 1, Figure 10's left panel) and OlmoBaseEval Easy (Figure 10's right panel).
PRINTED_MULTIPLES = {"olmix": [1.3, 1.4, 1.5, 1.6], "proportional": [2.0, 2.4, 2.8, 3.2]}
PRINTED_OBE_EASY_MULTIPLES = {"olmix": [1.2, 1.3, 1.4, 1.3], "proportional": [2.8, 3.1, 4.8, 5.9]}
# sections/abstract.tex:1: "MARINER's mixtures require 69--83\% less training compute than proportional mixing to reach
# the same loss, and 26--38\% less than the log-linear baseline" at 1e21 FLOPs: the savings 1 - 1 / multiple (%) over
# the two objectives.
PRINTED_SAVINGS = {"proportional": [69, 83], "olmix": [26, 38]}
LARGEST_SCALE = 1e21
# tab:scaling-main's accuracy column (sections/results.tex:41-44), mean accuracy (%) over the 51 components at 1e21.
PRINTED_TABLE_ACCURACY = {"proportional": "30.1", "unimax8": "32.7", "olmix": "35.1", "mariner": "36.4"}
# tab:scaling-main's losses (sections/results.tex:41-44) of the mixtures Figure 12 draws on their own objective: the
# 3e18 mean and standard deviation, then 2e19, 3e20 and 1e21 FLOPs.
PRINTED_ON_OBJECTIVE = {
    ("uncheatable", "proportional"): ["1.038", "0.001", "0.902", "0.770", "0.721"],
    ("uncheatable", "olmix"): ["1.002", "0.001", "0.873", "0.745", "0.700"],
    ("uncheatable", "mariner"): ["0.982", "0.001", "0.854", "0.729", "0.686"],
    ("obe_easy", "proportional"): ["1.198", "0.004", "0.972", "0.754", "0.673"],
    ("obe_easy", "olmix"): ["1.092", "0.004", "0.892", "0.676", "0.607"],
    ("obe_easy", "mariner"): ["1.068", "0.005", "0.868", "0.656", "0.589"],
}
# sections/results.tex:53: "The largest accuracy gains are in basic skills, math, and code": the groups of Figure 11
# with MARINER's largest accuracy gains over proportional mixing.
LARGEST_ACCURACY_GAINS = {"Basic", "Math", "Code"}
# Figure 14's All bars against the weighted sums of their rows' bars: they differ by floating rounding alone (measured
# 2.4e-16), since each run's aggregate and its proportional mean are those sums of their components.
AGGREGATE_TOLERANCE = 1e-12
# The rows of Figure 14 that sections/analysis.tex:8 names: "MARINER's full-objective mixtures do not lower the loss
# below proportional mixing on AO3, BBC News, and Wikipedia in Uncheatable Eval or on question answering in OlmoBaseEval
# Easy. MARINER's mixtures optimized for only these components lower their loss more than Olmix's do, but both raise
# the full-objective loss above proportional mixing."
TRADEOFF_ROWS = {
    "uncheatable": ("uncheatable/ao3_english", "uncheatable/bbc_news", "uncheatable/wikipedia_english"),
    "obe_easy": ("QA",),
}
# Figure 9's caption (sections/surrogate.tex:166), "Proportional mixing trains on every bucket for 0.9 epochs", and the
# largest number it prints in each column, by objective and mixture.
PRINTED_PROPORTIONAL_EPOCHS = "0.9"
PRINTED_EPOCH_MAXIMA = {
    ("uncheatable", "MARINER"): "5.3",
    ("uncheatable", "Olmix, cap 4, KL 0.05"): "3.2",
    ("uncheatable", "Olmix, no cap, no KL"): "16",
    ("obe_easy", "MARINER"): "7.5",
    ("obe_easy", "Olmix, cap 4, KL 0.005"): "4.0",
    ("obe_easy", "Olmix, no cap, no KL"): "17",
}
# The tasks Figure 17 labels, by the names the redraw gives them; the paper prints them as "Basic Skills: pattern
# recognition", "CSQA" and "SciQ" (sections/analysis.tex:72: "labels identify tasks with negative Olmix $R^2$").
LABELED_TASKS = {"Basic Skills: Simple Pattern Recognition", "CSQA", "SciQ"}
# Figure 16's correlations over the 280 designs (its caption, sections/analysis.tex:44: "Top: Uncheatable Eval BPB for
# 280 swarm mixtures"), as its columns print them: Pearson r of their BPB and Spearman rho of their ranks, by (source,
# target) setting.
TRANSFER_DESIGNS = 280
PRINTED_TRANSFER_CORRELATIONS = {
    ("llama_160m_1p2b", "qwen3_360m_1p6b"): ("0.94", "0.93"),
    ("llama_160m_1p2b", "llama_200m_6b"): ("0.83", "0.80"),
    ("qwen3_360m_1p6b", "llama_200m_6b"): ("0.65", "0.59"),
}
# sections/analysis.tex:56: "the best swarm mixture at Qwen3 360M/1.6B still ranks second of 280 at Llama 200M/6B".
PRINTED_BEST_TRANSFER_RANK = 2
FRONTIER_MIXTURES = 30  # Figure 18's caption (sections/analysis.tex:84): "each panel's 30 lowest-loss held-out mixtures"
# Figure 18, sections/analysis.tex:84. Each pair is the printed Spearman correlation on the best 30
# for MARINER (top) and Olmix (bottom).
PRINTED_FRONTIER_SPEARMAN = {
    "Uncheatable": (0.84, 0.69),
    "OlmoBaseEval Easy": (0.34, 0.09),
    "Arithmetic": (0.70, 0.59),
    "arXiv physics": (0.75, 0.60),
    "SciQ": (-0.23, 0.04),
}
# Its titles' signal-to-noise ratios.
PRINTED_FRONTIER_SNR = {"Uncheatable": 28, "OlmoBaseEval Easy": 13, "Arithmetic": 6, "arXiv physics": 16, "SciQ": 16}
# Figure 19 draws every held-out mixture of the two banks that has the component: 169 of the 170 Uncheatable ones, one
# having no Uncheatable components, and the 157 OlmoBaseEval Easy ones.
EXTRAPOLATION_POINTS = {"arXiv physics": 169, "SciQ": 157}
# arXiv physics's least-squares slope of the residual against distance, against SciQ's, in magnitude (measured 0.04):
# its residuals show "no comparable" trend.
SLOPE_RATIO = 0.1
# sections/analysis.tex:33: "the proxies place both minima where the target runs do, and FineMath's optimal epoch count
# is about seven times FLAN's"; Figure 15A labels the minima "lowest at 1.6 epochs" (FLAN) and "lowest at 11.1 epochs"
# (FineMath).
PRINTED_EPOCH_RATIO = 7
PRINTED_MINIMUM_EPOCHS = {FLAN.domain: "1.6", FINEMATH.domain: "11.1"}
# The package's fits of Figure 15's sweeps against the dataset's domain_sweeps_olmix_fits, in BPB over the mixture
# fraction (measured 6.8e-8).
DOMAIN_FIT_TOLERANCE = 1e-6
# Mean OlmoBaseEval Easy accuracy at 1e21 FLOPs: the abstract's "from 30.1\% to 36.4\%" (sections/abstract.tex:1) and
# Figure 1's caption (sections/introduction.tex:5).
PRINTED_ACCURACY = {("All", "proportional"): "30.1", ("All", "mariner"): "36.4"}
# The shares that Figures 1 and 2 mark with diamonds and a star: Figure 1's caption (sections/introduction.tex:5),
# "Simulated epoching moves the proxy's choice from 100\% to 53\% code on average (diamonds)", the matched proxies' mean
# selection, 8/15, which the target's follow-up run trains in starcoder_epoch_matching, and the unmatched proxy's pure
# StarCoder (sections/simulated_epoching.tex:16: "a proxy without simulated epoching, which selects 100\% StarCoder");
# and the target's optimum, the star at its "lowest tested target loss".
MARKED_SHARES = {"matched": 8 / 15, "unmatched": 1.0}
MARKED_OPTIMUM = 0.7
SHARE_TOLERANCE = 1e-12
PRINTED_EXCESS_AVOIDED = "75"  # Figure 1's caption: "closing 75\% of the gap to the lowest tested target loss"
# Figure 2's labels: each selection's materialized epochs and target loss, the target's optimum loss, the share of
# excess loss avoided, the epochs its top axes print at p = 0.6, 0.8 and 1.0, and its titles' FLOPs.
PRINTED_SELECTIONS = {"matched": ("8.5", "0.774"), "unmatched": ("0.87", "0.801")}
PRINTED_OPTIMUM_BPB = "0.766"
PRINTED_AVOIDED = "74.7"
PRINTED_EPOCH_ROWS = {
    "matched": ["9.5", "12.7", "15.8"],
    "unmatched": ["0.52", "0.70", "0.87"],
    "target": ["9.5", "12.7", "15.8"],
}
PRINTED_COMPUTE = ("2.49e+16", "6.66e+18")
# sections/analysis.tex:102: MARINER's "unregularized proposals measure within 0.005 BPB of its predictions on both
# objectives".
PROPOSAL_PREDICTION_GAP = 0.005
# Figure 8's caption: each bar is the measured loss's "mean $\pm$ std over three trainer seeds", the values that
# tab:a-baseline-validation prints for these four proposals (sections/appendix.tex:438-450).
PRINTED_VALIDATION_LOSSES = {
    ("uncheatable", "mariner"): ("0.9825", "0.0010"),
    ("uncheatable", "olmix"): ("1.0022", "0.0014"),
    ("uncheatable", "spline"): ("0.9857", "0.0014"),
    ("uncheatable", "regmix"): ("1.0006", "0.0004"),
    ("obe_easy", "mariner"): ("1.0678", "0.0052"),
    ("obe_easy", "olmix"): ("1.0922", "0.0040"),
    ("obe_easy", "spline"): ("1.0803", "0.0050"),
    ("obe_easy", "regmix"): ("1.0887", "0.0040"),
}
# Figure 1's caption (sections/introduction.tex:5) on its surrogate panel: "Only MARINER predicts the held-out rise near
# 100\% code (gray); its minimum (star) is at 58\% and Olmix's (diamond) at 100\%", the shares of the panel's 400-point
# grid where MARINER's predicted loss falls and then rises (sections/surrogate.tex:43: "so that the predicted loss can
# fall and then rise as a bucket is upweighted") and where Olmix's monotone fit picks pure StarCoder
# (sections/abstract.tex:1: models that "predict a loss that changes monotonically as the weight on a source increases
# ... cannot represent a task loss that first falls and then rises"). Boosted trees reach the 90% mean but stay flat
# past it, below the measured 100% mean (sections/introduction.tex:19: "its trees cannot predict additional harm from
# repeating a bucket beyond its sampled range").
MARKED_MARINER_OPTIMUM = "58"
# Figures 22 and 23 (Figure 22's caption, sections/appendix.tex:466): "Bands are 95\% $t$-intervals over ten
# subset/fold draws", and Figure 23's caption (:476): "Hollow diamonds mark swarm sizes at which released RegMix's fits
# are constant": its fits are constant at the five smallest swarms, of 21 to 61 mixtures, on both objectives.
LEARNING_CURVE_DRAWS = 10
CONSTANT_FIT_MIXTURES = [21, 31, 41, 51, 61]
# Figure 22's caption (sections/appendix.tex:466): "MARINER's ablations select mixtures with similar regret, although
# they rank mixtures with different accuracy." On the full swarm every ablation's regret interval overlaps MARINER's,
# and these two ablations' Spearman intervals lie below MARINER's.
WORSE_RANKING_ABLATIONS = (Method.MARINER_CONVEX, Method.MARINER_ADDITIVE)
# sections/appendix.tex:267: the natural cubic spline "also needs more runs than MARINER to reach the same
# cross-validated rank correlation". The smallest swarm, in mixtures, at which each model's pooled Spearman
# reaches a level, 0.9 on Uncheatable and 0.8 on OlmoBaseEval Easy; and the same line's "The natural cubic spline
# ranks the full Qwen3 360M/1.6B swarm slightly better than MARINER under cross-validation".
SPEARMAN_LEVELS = {"uncheatable": 0.9, "obe_easy": 0.8}
FIRST_MIXTURES_AT_LEVEL = {Method.MARINER: 101, Method.SPLINE: 161}
# sections/appendix.tex:484: "MARINER's prediction is closer to the measured loss than the baseline's own at every
# baseline's endpoint except Olmix's and at all ten midpoints".
BLEND_MIDPOINTS = 10
# Olmix's released curves are its released per-task laws at each blend of the two proposals (measured 2.2e-16 BPB).
OLMIX_CURVE_TOLERANCE = 1e-12
# sections/appendix_analysis.tex:104: "Only two of the 39 removals change the OlmoBaseEval Easy mean detectably,
# even though that mean varies across the swarm by 12.6 times its repeat standard deviation". The paper's Figure 27
# annotates the two, Stack-Edu and Stack-Edu FIM, 11 and 8, and 24 cells in all, 20 of them red.
REMOVALS = 39
PRINTED_MEAN_REMOVALS = {"Stack-Edu": "11", "Stack-Edu FIM": "8"}
PRINTED_MEAN_SNR = "12.6"
ANNOTATED_CELLS = 24
RAISING_CELLS = 20
# sections/appendix_analysis.tex:119: Holm's method's "first step requires $|T_{t,i}|>4.4$ with one run per removal";
# and :121: "only two of these 26 removals move any task detectably".
PRINTED_HOLM_THRESHOLD = "4.4"
DETECTABLE_TOPIC_REMOVALS = {"Art & design (H)", "Health (H)"}
# Its rows: "each Common Crawl topic's row holds its high-quality (H, left) and low-quality (L, right) buckets" (the
# caption, sections/appendix_analysis.tex:109), 13 rows for "the 26 Common Crawl topic buckets" (:121), then Dolma 3's
# four other sources and Dolmino's nine buckets, one row each; each source's rows by decreasing pool, as in the paper's
# figure.
QUALITY_SIDES = (" (H)", " (L)")
REMOVAL_ROWS = {COMMON_CRAWL: 13, DOLMA3: 4, DOLMINO: 9}
# sections/appendix_analysis.tex:219 and Figure 28's caption (:224): the Uncheatable proposal exceeds the swarm's
# sampled range for "Common Crawl literature~(H) and olmOCR PDFs HQ", and the OlmoBaseEval Easy proposal "stays within
# every bucket's sampled range"; the faint dots are "the 280 mixtures of the Qwen3 360M/1.6B swarm".
OUTSIDE_SUPPORT = {"uncheatable": {"Literature (H)", "olmOCR PDFs HQ"}, "obe_easy": set()}
SWARM_FIT_RUNS = 280
SWARM_BUCKETS = 39  # sections/experimental_setup.tex:65: the corpus is partitioned "into 39 buckets"
# The swarm's runs at zero epochs, which sit "in the shaded column at the left" with the zero-weight proposals (Figure
# 28's caption, sections/appendix_analysis.tex:224): each bucket's removal run, and one sampled run without Wikipedia.
ZERO_EPOCH_CELLS = 40
# Figure 26's legends print each token budget's minimizing StarCoder epochs, by the StarCoder subset's repetition
# relative to the target run's, from the smallest budget (1.00B tokens) to the largest (7.41B).
# sections/appendix.tex:499: "With the token budget fixed, the full pool and the subsets at up to a quarter of the
# target's repetition put the minimum at StarCoder fractions of 0.8 to 1."
MILD_REPETITION = 0.25
MILD_MINIMUM_SHARES = (0.8, 1.0)
PRINTED_REPLAY_EPOCHS = {
    0.125: ["3.0", "3.3", "3.3", "3.3"],
    0.25: ["6.0", "5.3", "6.6", "6.6"],
    0.5: ["8.6", "10.6", "10.6", "11.9"],
    1.0: ["9.3", "10.6", "13.2", "18.5"],
    2.0: ["9.0", "13.2", "15.9", "21.2"],
    4.0: ["10.6", "14.9", "15.9", "21.2"],
}
# Its caption (sections/appendix.tex:513): "the shift is not monotone at every degree of downsampling". The minimizing
# epochs fall from one budget to the next only at 1/4x, from the smallest budget to the second: (repetition, step).
REPLAY_EPOCH_FALLS = [(0.25, 0)]
# Figure 20's caption (sections/analysis.tex:115): "Proportional mixing has 3.6\% StarCoder and 96.4\% Nemotron-CC web
# text"; "In panels A and B, all three paths start from a 210M-parameter model trained on 1.0B tokens"; "The three paths
# in panels A and B are at the 3.8\% setting, as highlighted in panels C and D"; and "Filled points use mean losses over
# five fresh seeds, and hollow points use fitted quartic loss surfaces". Figure 29 keeps its panels and marks (its
# caption, sections/appendix_analysis.tex:308).
PRINTED_PROPORTIONAL_MIXTURE = ("3.6", "96.4")
PRINTED_PATH_START = ("210M", "1.0B")
PRINTED_TARGET_SUPPORT = "3.8%"
BLOCK_PAIRS = 5
# The two-phase sweep's blocks of token budget and StarCoder pool, Holm-corrected "over the 28 blocks"
# (sections/appendix_analysis.tex:301), and the three paths' cells beyond their shared start that only the fitted
# surfaces measure: three on each path that adds parameters.
CURRICULA_BLOCKS = 28
FITTED_PATH_POINTS = {ComputePath.TOKENS: 0, ComputePath.TOKENS_AND_PARAMETERS: 3, ComputePath.PARAMETERS: 3}
# sections/analysis.tex:119: the two-phase gain "was significant only at our largest token budget with the three
# smallest StarCoder subsets".
SIGNIFICANT_SUBSETS = 3
# sections/appendix_analysis.tex:303: the selected schedule's "gain can be negative, as it is at the three largest values
# of $S/D$, where the best single-phase mixture is nearly all StarCoder": at the longest budget, the gains below zero are
# those of the three pools with the most StarCoder per training token.
NEGATIVE_POOLS = 3
# sections/appendix_analysis.tex:317: the matched-compute sweep "follows three paths from a 210M-parameter model trained
# on 1.0B tokens to compute scales up to $6.5\times10^{18}$ FLOPs: one adds tokens, one adds parameters up to 1.2B, and
# one adds both. We trained 714 schedules across its ten cells"; and "A cell went to a fresh-seed test only if its first
# 23 schedules gave a single-seed gain of at least 0.005 BPB. Only the cell with the most tokens qualified, and its
# selected two-phase schedule beat its selected single-phase mixture in all eight fresh paired seeds."
PRINTED_LARGEST_COMPUTE = "6.5e+18"
PRINTED_LARGEST_MODEL = "1.2B"
MATCHED_CELLS = 10
FRESH_SEED_GAIN = 0.005
CONFIRMATION_PAIRS = 8
CONFIRMATION_TABLE = "starcoder_curricula_matched_nd_confirmation"
# sections/appendix_analysis.tex:313 sizes the three gains of Figure 29D that stay positive after Holm correction: "At
# 7.4B tokens the selected schedules lowered programming-languages BPB by 0.008, 0.010, and 0.014 at one, two, and four
# times the target's repetition", "which is 0.9\% to 1.5\% of the loss of the selected single-phase mixtures."
CONFIRMED_REPETITIONS = [1.0, 2.0, 4.0]
PRINTED_SCHEDULE_GAINS = ["0.008", "0.010", "0.014"]
PRINTED_LOSS_SHARES = ("0.9", "1.5")
# "The selected schedules' gains were 3\% to 12\% of the gain from choosing the single-phase mixture instead of the
# proportional weight", where "a single run at the proportional weight of 3.6\% StarCoder measured 0.22, 0.17, and 0.11
# BPB above the selected single-phase mixtures."
PRINTED_PROPORTIONAL_SHARE = "3.6"
PRINTED_PROPORTIONAL_GAPS = ["0.22", "0.17", "0.11"]
PRINTED_GAP_SHARES = ("3", "12")
# "Extrapolated beyond 7.4B tokens, the fitted laws reach the losses of the three selected schedules at 1.15, 1.20, and
# 1.19 times the tokens" (measured 1.1452, 1.2031 and 1.1887; other starts of the fit move them by 1e-6), which
# sections/analysis.tex:119 rounds to "at most 20\% longer"; and "The proportional weight would need more than seven
# times the tokens to reach the selected single-phase mixtures' losses".
PRINTED_TOKEN_MULTIPLES = ["1.15", "1.20", "1.19"]
PROPORTIONAL_TOKEN_MULTIPLE = 7.0
# sections/appendix_analysis.tex:315: at the target's repetition the selected schedule "trained on 86\% StarCoder during
# the decay, and its C4 BPB was 0.028 higher than that of the selected single-phase mixture"; at two and four times the
# repetition "the selected schedules trained on 50\% and 28\% StarCoder during the decay, and C4 BPB changed by at most
# 0.001."
PRINTED_DECAY_SHARES = ["86", "50", "28"]
PRINTED_C4_RISE = "0.028"
PRINTED_C4_CHANGE = "0.001"
# starcoder_transition's sub-table of the mean losses of each selected pair's two-phase and single-phase runs at their
# evaluation steps, and its name for C4 BPB.
PAIR_MEANS = "eval_double_differences"
PAIR_MEAN_COLUMNS = ["arm", "step", "p0", "p1", "metric", "switched_mean", "tied_mean"]
C4_METRIC = "C4"
# Figure 30's caption (sections/appendix_analysis.tex:371): panel A's switch "raises StarCoder from 0.02 to 0.82 when
# the learning-rate decay begins", its gaps "relative to their values 64 steps before it" over "eight seeds", and
# panel B's "five paired seeds".
SWITCH_SHARES = (0.02, 0.82)
SWITCH_LR_STATE = "decay onset"  # starcoder_transition's name for the start of the learning-rate decay
# The traced arm's label in starcoder_transition names its StarCoder subset, m100a, which the caption calls "the target
# run's repetition", and the single-phase runs it is paired with, "tied" at the schedule's average share: with the
# decay at DECAY_START, 0.8 x 0.02 + 0.2 x 0.82 = 0.18 ("vs tied 0.18").
SWITCH_POOL = "m100a"
SWITCH_BASELINE_LEAD = 64
SWITCH_PAIRS = 8
RAMP_PAIRS = 5
# sections/appendix_analysis.tex:375: "Smoothing gave no detectable improvement in final programming-languages BPB, and
# three of the five tested ramps increased it ... Ramps of up to 512 steps changed the mean final programming-languages
# BPB by at most 0.0005. The 128-, 2,048-, and 5,632-step ramps raised it in every seed."
TESTED_RAMPS = 5
NARROW_RAMP_WIDTH = 512
NARROW_RAMP_CHANGE = 0.0005
RAISING_RAMP_WIDTHS = (128, 2048, 5632)
# Figure 31's caption (sections/appendix_analysis.tex:381): "each mixture block of 2,048 sequences (16 training steps)",
# and "All ramps are centered on the start of the decay, 80\% of the way through training."
BLOCK_SEQUENCES = 2048
BLOCK_STEPS = 16
DECAY_START = 0.8
# sections/appendix_analysis.tex:375: the selected schedule "raises StarCoder from 0 to 0.28 when the decay begins".
PRINTED_DECAY_SHARE = "0.28"


def epoch_label(value: float) -> str:
    return f"{value:.2f}" if value < 1 else f"{value:.1f}"


def test_write_figures_writes_the_named_figure_reproducibly(tmp_path):
    out = tmp_path / "out"
    paths = write_figures(tmp_path, out, [TERMS])
    assert paths == [out / f"{FIGURES[TERMS].stem}.pdf"]
    assert [path.name for path in out.iterdir()] == [paths[0].name]
    written = paths[0].read_bytes()
    assert written.startswith(b"%PDF")
    assert b"CreationDate" not in written
    # The PDFs carry no creation date, so drawing a figure again on the same machine gives the same bytes.
    write_figures(tmp_path, out, [TERMS])
    assert paths[0].read_bytes() == written


def test_write_figures_names_an_unknown_label(tmp_path):
    # fig:b5 comes first and would fail to read the empty snapshot if anything were drawn before the check.
    with pytest.raises(ValueError, match="fig:nope"):
        write_figures(tmp_path, tmp_path, ["fig:b5", "fig:nope"])
    assert list(tmp_path.iterdir()) == []


def test_cli_figures_exits_nonzero_on_unknown_label(tmp_path, capsys):
    assert main(["figures", "--data", str(tmp_path), "--out", str(tmp_path), "--only", "fig:nope"]) != 0
    assert "fig:nope" in capsys.readouterr().err


def check_mariner_terms(values: dict[str, pd.DataFrame]) -> None:
    """Figure 5's caption (sections/surrogate.tex:66): "dots mark each threshold, $E=e^{\\tau}-1$ epochs", on each harm
    curve."""
    harm = values["harm"]
    for activation in values["activations"].itertuples():
        assert f"{activation.epochs:.2g}" == PRINTED_ACTIVATIONS[float(activation.tau)]
        # The squared softplus activates where its argument log(1 + E) - tau crosses zero.
        assert activation.harm == pytest.approx(SOFTPLUS_AT_ZERO**2, rel=1e-12)
        curve = harm[harm["tau"] == activation.tau]
        on_curve = np.interp(np.log(activation.epochs), np.log(curve["epochs"]), curve["harm"])
        assert on_curve == pytest.approx(activation.harm, abs=HARM_CURVE_TOLERANCE)


def test_mariner_terms_mark_each_harm_activation_at_the_papers_epochs(tmp_path):
    """Figure 5 reads no table, so it is drawn and checked without a snapshot."""
    check_mariner_terms(FIGURES[TERMS].draw(tmp_path).values)


def small_epoch_matching() -> pd.DataFrame:
    """A two-share sweep: two trainer seeds of each proxy and one matched subset, whose share-0 runs are the unmatched
    proxy's, and the target at both shares."""
    rows = []
    for seed in (1, 2):
        rows.append({"observation_id": f"u0_{seed}", "arm": "unmatched", "trainer_seed": seed, "starcoder_weight": 0.0})
        rows.append({"observation_id": f"u1_{seed}", "arm": "unmatched", "trainer_seed": seed, "starcoder_weight": 1.0})
        rows.append(
            {
                "observation_id": f"m1_{seed}",
                "arm": "matched",
                "subset_seed": 7,
                "trainer_seed": seed,
                "starcoder_weight": 1.0,
            }
        )
    rows += [
        {"observation_id": f"t{share:g}", "arm": "target", "trainer_seed": 1, "starcoder_weight": share}
        for share in (0.0, 1.0)
    ]
    runs = pd.DataFrame(rows)
    return runs.assign(
        starcoder_epochs=runs["starcoder_weight"],
        programming_languages_bpb=1.0 + runs.index / 100,
        train_tokens=100,
        starcoder_subset_tokens=100,
        web_pool_tokens=1000,
        compute_flops=1e16,
    )


def write_starcoder_table(root: Path, name: str, frame: pd.DataFrame) -> None:
    """A snapshot at ``root`` of the one StarCoder table ``name``, as CSV."""
    table = Path("data/starcoder") / f"{name}.csv"
    (root / table).parent.mkdir(parents=True)
    frame.to_csv(root / table, index=False)
    entry = {"table": name, "path": table.as_posix(), "format": "csv"}
    (root / "MANIFEST.json").write_text(json.dumps({"tables": [entry]}))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda runs: pd.concat([runs, runs.iloc[[2]].assign(observation_id="m1_1_again")]), "repeats runs"),
        (lambda runs: runs[runs["observation_id"] != "m1_2"], "lacks a run"),
    ],
    ids=["repeated", "missing"],
)
def test_epoch_matching_refuses_repeated_or_missing_runs(tmp_path, edit, message):
    write_starcoder_table(tmp_path, EPOCH_MATCHING_TABLE, edit(small_epoch_matching()))
    with pytest.raises(ValueError, match=message):
        epoch_matching(tmp_path)


def test_cli_figures_names_the_table_and_column_a_snapshot_lacks(tmp_path, capsys):
    """A snapshot whose starcoder_epoch_matching lacks the loss column cannot draw Figure 2: the command stops with the
    input-error status and names the table and the column, where pandas would raise a bare KeyError."""
    write_starcoder_table(tmp_path, EPOCH_MATCHING_TABLE, small_epoch_matching().drop(columns=EPOCH_MATCHING_BPB))
    argv = ["figures", "--data", str(tmp_path), "--out", str(tmp_path / "out"), "--only", "fig:epoch-matching"]
    assert main(argv) == INPUT_ERROR_STATUS
    error = capsys.readouterr().err
    assert EPOCH_MATCHING_TABLE in error and EPOCH_MATCHING_BPB in error


def test_holm_scales_each_p_value_by_the_hypotheses_left():
    """Holm's step-down correction, which Figure 27 applies: the p-values in increasing order times 4, 3, 2 and 1,
    then made non-decreasing in that order. Bonferroni's correction would give 0.12, 0.04, 0.16 and 0.02."""
    p_values = np.array([0.03, 0.01, 0.04, 0.005])
    np.testing.assert_allclose(holm(p_values), [0.06, 0.03, 0.06, 0.02], rtol=0, atol=1e-15)


@pytest.mark.parametrize("note_column", [True, False], ids=["empty note column", "no note column"])
def test_switch_gaps_keep_every_row_when_no_offline_row_has_a_note(note_column):
    """Figure 30 leaves out the offline rows that carry a note, the within-run changes of other arms. A table whose
    rows carry none, with an empty note column or none, keeps every row of the traced arm."""
    switch = {"arm": SWITCH_ARM, "label": "P3", "p0": 0.02, "p1": 0.82, "lr_state": "decay onset", "switch_step": 100.0}
    rows = [{"table": "eval_double_differences", **switch, "n": 8.0}]
    rows += [
        {
            "table": "switch_window_offline_double_differences",
            "arm": SWITCH_ARM,
            "metric": metric,
            "step": 100.0 + lag,
            "lag": float(lag),
            "n": 8.0,
            "double_diff": 0.1,
            "ci": 0.01,
            "baseline_step": 36.0,
        }
        for metric in ("PL", "C4")
        for lag in (0, 64)
    ]
    transition = pd.DataFrame(rows)
    if note_column:
        transition["note"] = None
    assert len(switch_values(transition)["gaps"]) == 4


def check_pipeline(values: dict[str, pd.DataFrame]) -> None:
    """Figure 1 and its caption (sections/introduction.tex:5): the excess loss that simulated epoching avoids and the
    shares its repetition panel marks, its surrogate panel's optima and trees, its compute multiples, and the
    accuracies of its caption and the abstract."""
    assert f"{100 * values['summary']['excess_loss_avoided'].iloc[0]:.0f}" == PRINTED_EXCESS_AVOIDED
    selections = values["selections"].set_index("arm")["share"]
    for arm, share in MARKED_SHARES.items():
        assert selections[arm] == pytest.approx(share, abs=SHARE_TOLERANCE)
    assert values["target_optimum"]["share"].iloc[0] == MARKED_OPTIMUM
    optima = values["surrogate_optima"].set_index("model")["share"]
    grid = values["surrogate_curves"]["share"]
    assert grid.min() < optima["mariner"] < grid.max()  # an interior optimum
    assert f"{100 * optima['mariner']:.0f}" == MARKED_MARINER_OPTIMUM
    assert optima["olmix"] == MARKED_SHARES["unmatched"]
    plateaus = values["surrogate_trees"]
    means = values["surrogate_means"].set_index("share")["bpb"]
    last = plateaus.iloc[-1]  # the trees' last plateau runs to pure StarCoder
    assert last["share_left"] < max(share for share in means.index if share < 1.0)  # flat from below the 90% mean on
    assert last["bpb"] < means[1.0]
    multiples = values["multiples"].sort_values("compute_flops")
    for baseline, printed in PRINTED_MULTIPLES.items():
        assert multiples.loc[multiples["baseline"] == baseline, "multiple"].round(1).tolist() == printed
    accuracy = values["accuracy"].set_index(["group", "method"])["accuracy"]
    for key, printed in PRINTED_ACCURACY.items():
        assert f"{accuracy.loc[key]:.1f}" == printed


def check_epoch_matching(values: dict[str, pd.DataFrame]) -> None:
    """Figure 2: the shares it marks, each selection's printed epochs and target loss ("0.774", "0.801"), the target's
    optimum ("0.766"), "74.7% less excess loss", the epochs its top axes print, and its titles' FLOPs."""
    for selection in values["selections"].itertuples():
        assert selection.share == pytest.approx(MARKED_SHARES[str(selection.arm)], abs=SHARE_TOLERANCE)
        assert (epoch_label(selection.epochs), f"{selection.target_bpb:.3f}") == PRINTED_SELECTIONS[str(selection.arm)]
    optimum = values["target_optimum"].iloc[0]
    assert optimum["share"] == MARKED_OPTIMUM
    assert f"{optimum['bpb']:.3f}" == PRINTED_OPTIMUM_BPB
    summary = values["summary"].iloc[0]
    assert f"{100 * summary['excess_loss_avoided']:.1f}" == PRINTED_AVOIDED
    assert (f"{summary['proxy_flops']:.3g}", f"{summary['target_flops']:.3g}") == PRINTED_COMPUTE
    for arm, rows in values["epochs"].groupby("arm"):
        assert [epoch_label(epochs) for epochs in rows.sort_values("share")["epochs"]] == PRINTED_EPOCH_ROWS[str(arm)]


def check_matched_compute_scaling(values: dict[str, pd.DataFrame]) -> None:
    """Figure 3's caption (sections/simulated_epoching.tex:36): "Increasing training tokens shifts the optimum toward
    more epochs; increasing model size shifts it toward fewer. Scaling both at fixed TPP produces a milder shift toward
    more epochs. Compute is matched within 3\\% across columns.\" """
    minima = values["minima"]
    epochs = {track: rows["epochs"].to_numpy() for track, rows in minima.groupby("track")}
    assert (np.diff(epochs[Track.FIXED_PARAMETERS]) > 0).all()  # more tokens at one model size
    assert (np.diff(epochs[Track.FIXED_TOKENS]) < 0).all()  # a larger model at one token budget
    assert (np.diff(epochs[Track.FIXED_TPP]) > 0).all()
    tpp_shift = epochs[Track.FIXED_TPP][-1] - epochs[Track.FIXED_TPP][0]
    tokens_shift = epochs[Track.FIXED_PARAMETERS][-1] - epochs[Track.FIXED_PARAMETERS][0]
    assert tpp_shift < tokens_shift
    # The paths' k-th sweeps train at matched compute: the columns of the paper's panels.
    flops = np.stack([rows["compute_flops"].to_numpy(float) for _, rows in minima.groupby("track")])
    assert np.isfinite(flops).all()
    assert (flops.max(axis=0) / flops.min(axis=0) - 1 <= COMPUTE_MATCH).all()
    # Its insets' printed optima and compute, and each path's printed optimum-share law.
    for track, rows in minima.groupby("track"):
        assert [round(optimum, 1) for optimum in rows["epochs"]] == PRINTED_OPTIMUM_EPOCHS[Track(track)]
        assert [f"{compute:.2g}" for compute in rows["compute_flops"]] == PRINTED_FLOPS
    for law in values["path_laws"].itertuples():
        rounded = float(f"{law.reference:.3g}")
        coefficient = float(law.share_coefficient) * (rounded / float(law.reference)) ** float(law.share_exponent)
        assert (round(coefficient, 3), round(law.share_exponent, 3)) == PRINTED_SHARE_LAWS[Track(law.track)]


def check_olmix_capacity_failure(values: dict[str, pd.DataFrame]) -> None:
    """Figure 4's caption (sections/surrogate.tex:16): "Olmix's fits (dashed pink) are monotone, so it picks an endpoint
    at every budget", while MARINER's fitted minima are interior, as the measured losses are "lowest at an intermediate
    StarCoder share at every compute scale" (:20). And sections/surrogate_properties.tex:23: "the lowest-compute curve
    dips by more than 0.22 BPB".
    """
    observations = values["observations"]
    picks = values["olmix_picks"].set_index("curve")
    minima = values["mariner_minima"].set_index("curve")
    for curve, rows in observations.groupby("curve"):
        low, high = rows["share"].min(), rows["share"].max()
        assert picks.at[str(curve), "share"] in (low, high)
        assert low < minima.at[str(curve), "share"] < high
    lowest = observations[observations["train_tokens"] == observations["train_tokens"].min()].sort_values("share")
    assert lowest["bpb"].iloc[0] - lowest["bpb"].min() > LOWEST_COMPUTE_DIP


# Table 10, sections/appendix.tex:288-301. (RMSE, Spearman) for the three plotted models, in the order
# in-sample, cross-validated, held-out set, best held-out.
FIT_SCORES = {
    ("uncheatable", "mariner"): [(0.0048, 0.984), (0.0076, 0.960), (0.0136, 0.953), (0.0038, 0.931)],
    ("uncheatable", "olmix"): [(0.0080, 0.946), (0.0123, 0.899), (0.0204, 0.857), (0.0145, 0.589)],
    ("uncheatable", "regmix"): [(0.0037, 0.989), (0.0100, 0.911), (0.0199, 0.863), (0.0190, 0.613)],
    ("obe_easy", "mariner"): [(0.0184, 0.943), (0.0248, 0.878), (0.0200, 0.958), (0.0089, 0.802)],
    ("obe_easy", "olmix"): [(0.0217, 0.883), (0.0308, 0.821), (0.0301, 0.947), (0.0314, 0.693)],
    ("obe_easy", "regmix"): [(0.0082, 0.982), (0.0244, 0.862), (0.0320, 0.956), (0.0368, 0.779)],
}
FIT_SETS = ("in_sample", "oof", "heldout", "below_swarm")
# sections/surrogate.tex:127, held-out exposures and those that measure below the best swarm run.
HELDOUT_COUNTS = {"uncheatable": (425, 126), "obe_easy": (264, 95)}


def check_fit_scores(values: dict[str, pd.DataFrame], evaluations: tuple[str, ...]) -> None:
    scores = values["scores"].set_index(["objective", "model", "evaluation"])
    for pair, row in FIT_SCORES.items():
        for evaluation in evaluations:
            cell = (*pair, evaluation)
            assert (round(scores.at[cell, "rmse"], 4), round(scores.at[cell, "spearman"], 3)) == row[
                FIT_SETS.index(evaluation)
            ]


def check_fit_quality(values: dict[str, pd.DataFrame]) -> None:
    """Figure 6, sections/surrogate.tex:123 and :127. MARINER predicts below the best swarm run for nearly
    all the held-out coordinates that beat it, while both baselines stay above it for most of them."""
    check_fit_scores(values, ("oof", "heldout", "below_swarm"))
    objectives = values["objectives"].set_index("objective")
    points = values["points"]
    scores = values["scores"]
    for objective, (total, below_count) in HELDOUT_COUNTS.items():
        held = points[(points["objective"] == objective) & (points["evaluation"] == "heldout")]
        best = objectives.loc[objective, "best_swarm_bpb"]
        below = held[held["measured_bpb"] < best]
        assert (len(held), len(below)) == (total, below_count)
        zoom = scores[(scores["objective"] == objective) & (scores["evaluation"] == "below_swarm")]
        assert (zoom["n"] == below_count).all()
        assert (below["mariner"] < best).mean() > 0.95
        assert (below[["olmix", "regmix"]] < best).mean().max() < 0.5


def check_fit_insample(values: dict[str, pd.DataFrame]) -> None:
    """Figure 21, sections/appendix.tex:270, :275 and :280. Tuned RegMix has the lowest in-sample error
    and the largest increase under cross-validation, comparing the same non-anchor runs."""
    check_fit_scores(values, ("in_sample", "oof"))
    scores = values["scores"]
    assert (scores["n"] == SWARM_FIT_RUNS - 1).all()
    for objective, rows in scores.groupby("objective"):
        errors = rows.pivot(index="model", columns="evaluation", values="rmse")
        assert errors["in_sample"].idxmin() == (errors["oof"] - errors["in_sample"]).idxmax() == "regmix"
        points = values["points"][values["points"]["objective"] == objective]
        measured = points.pivot(index="observation_id", columns="evaluation", values="measured_bpb")
        np.testing.assert_array_equal(measured["in_sample"], measured["oof"])


def check_fit_bands(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """sections/surrogate.tex:123 and sections/appendix.tex:275 specify proportional-repeat SD. Compare with
    the independent reliability table of the ten repeats (sections/appendix_analysis.tex:17, :28)."""
    noise = read_table(snapshot, "fits_reliability")
    noise = noise[noise["task_id"].isna()].set_index("source_table")
    for row in values["objectives"].itertuples():
        expected = noise.loc[RELIABILITY_SOURCES[str(row.objective)], "repeat_sd"]
        assert row.repeat_sd == pytest.approx(expected, abs=1e-7, rel=0)


def check_large_scale_target(values: dict[str, pd.DataFrame]) -> None:
    """Figure 13, sections/results.tex:79, and sections/appendix.tex:647-649. Three paired anchors, the
    mean of the two reference-solution scores, the equal-loss multiples and the shared-floor extrapolation."""
    pts = values["points"]
    np.testing.assert_allclose(
        pts["target_bpb"], pts[["humaneval_10shot_bpb", "gsm8k_5shot_bpb"]].mean(axis=1), rtol=1e-14
    )
    anchors = pts[pts["model"] != "run_67b"]
    paired = anchors.pivot(index="total_parameters", columns="arm", values="target_bpb")
    assert (paired.index.to_numpy() / 1e9).round(1).tolist() == [0.7, 2.0, 4.8]
    assert (paired["optimized"] < paired["proportional"]).all()
    optimized = pts[pts["arm"] == "optimized"].sort_values("compute_flops")
    np.testing.assert_allclose(
        optimized["proportional_compute_to_match"] / optimized["compute_flops"], optimized["multiplier"]
    )
    assert optimized["multiplier"].round(1).tolist() == [1.7, 2.5, 1.9, 2.5]
    laws = pts.drop_duplicates("arm").set_index("arm")
    assert laws["law_e"].round(3).tolist() == [0.207, 0.207]
    law = laws.loc["proportional"]
    np.testing.assert_allclose(
        law["law_e"] + law["law_a"] * optimized["proportional_compute_to_match"] ** -law["law_alpha"],
        optimized["target_bpb"],
        rtol=1e-11,
    )
    target = optimized.loc[optimized["model"] == "run_67b"].iloc[0]
    assert round(target["target_bpb"], 3) == 0.252
    extrapolations = values["law_curves"][values["law_curves"]["extrapolated"]]
    for arm, printed in (("optimized", 0.252), ("proportional", 0.262)):
        curve = extrapolations[extrapolations["arm"] == arm]
        loss = np.interp(np.log(target["compute_flops"]), np.log(curve["compute_flops"]), curve["bpb"])
        assert round(loss, 3) == printed


def check_learning_curves(values: dict[str, pd.DataFrame]) -> None:
    """Figure 7's caption (sections/surrogate.tex:143): "MARINER selects runs with lower regret than Olmix and both
    RegMix variants at nearly every swarm size."

    Of the 24 swarm sizes and objectives, MARINER's mean ratio is the lowest at all but one: OlmoBaseEval Easy at 240
    runs, where tuned RegMix's is 0.002 lower.
    """
    ratios = values["regret_ratios"].pivot_table(index=["objective", "swarm_size"], columns="model", values="ratio")
    assert ratios.notna().all().all()
    others = ratios[[Method.OLMIX.value, Method.REGMIX.value, Method.REGMIX_RELEASED.value]].min(axis=1)
    assert len(ratios) == 24
    assert (ratios[Method.MARINER.value] >= others).sum() <= 1


def check_proposal_predictions(values: dict[str, pd.DataFrame]) -> None:
    """Figure 8. sections/analysis.tex:102: MARINER's proposals "measure within 0.005 BPB of its predictions on both
    objectives". And sections/surrogate.tex:150 on the 4x4 matrix of predictions: "MARINER's predicted loss is also the
    closest to the measured loss at every mixture in Figure~\\ref{fig:proposal-predictions} except Olmix's, and only
    MARINER correctly predicts that its own mixture has the lowest loss on both objectives" (MARINER's predictions and
    the measured losses both rank its mixture lowest, so no other model's prediction of its own mixture as lowest is
    correct), and "Tuned RegMix orders the four mixtures correctly on OlmoBaseEval Easy". Its bars are the means and
    standard deviations over the three trainer seeds that tab:a-baseline-validation prints
    (``PRINTED_VALIDATION_LOSSES``). The redraw raises unless the snapshot holds all four models' predictions of every
    proposal."""
    summary = values["measured_summary"].set_index(["objective", "proposal"])
    predictions = values["predictions"]
    mariner, olmix, regmix = Method.MARINER.value, Method.OLMIX.value, Method.REGMIX.value
    for objective in OBJECTIVES:
        measured = summary["mean_bpb"].xs(objective, level="objective")
        predicted = predictions[predictions["objective"] == objective].pivot(
            index="proposal", columns="predictor", values="predicted_bpb"
        )
        assert abs(measured[mariner] - predicted.at[mariner, mariner]) <= PROPOSAL_PREDICTION_GAP
        closest = predicted.sub(measured, axis=0).abs().idxmin(axis=1)  # the closest model, by proposal
        assert (closest.drop(index=olmix) == mariner).all()
        assert closest[olmix] != mariner
        assert predicted[mariner].idxmin() == measured.idxmin() == mariner
        if objective == "obe_easy":
            assert predicted[regmix].sort_values().index.tolist() == measured.sort_values().index.tolist()
    runs = values["measured"].groupby(["objective", "proposal"])["bpb"]
    assert (runs.size() == len(TRAINER_SEEDS)).all()
    np.testing.assert_allclose(summary["sd_bpb"], runs.std(ddof=1).loc[summary.index], rtol=1e-12, atol=0)
    np.testing.assert_allclose(summary["mean_bpb"], runs.mean().loc[summary.index], rtol=1e-12, atol=0)
    printed = {key: (f"{row.mean_bpb:.4f}", f"{row.sd_bpb:.4f}") for key, row in summary.iterrows()}
    assert printed == PRINTED_VALIDATION_LOSSES


def check_accuracy_vs_bpb(values: dict[str, pd.DataFrame]) -> None:
    """Figure 11: the per-task accuracies average to tab:scaling-main's accuracy column (sections/results.tex:41-44),
    30.1, 32.7, 35.1 and 36.4%; sections/results.tex:53: "mean accuracy on OlmoBaseEval Easy follows the four
    mixtures' BPB ordering"; and its groups with the largest gains of MARINER over proportional mixing
    (``LARGEST_ACCURACY_GAINS``)."""
    accuracy = values["accuracy"]
    all_tasks = accuracy[accuracy["group"] == ALL_TASKS].set_index("method")
    assert {method: f"{value:.1f}" for method, value in all_tasks["accuracy"].items()} == PRINTED_TABLE_ACCURACY
    by_bpb = all_tasks.sort_values("bpb")
    assert by_bpb["accuracy"].is_monotonic_decreasing
    groups = accuracy[accuracy["group"] != ALL_TASKS].pivot(index="group", columns="method", values="accuracy")
    gains = groups[Method.MARINER.value] - groups[Method.PROPORTIONAL.value]
    assert set(gains.nlargest(len(LARGEST_ACCURACY_GAINS)).index) == LARGEST_ACCURACY_GAINS


def check_scaling_curves(values: dict[str, pd.DataFrame]) -> None:
    """Figure 10's compute multiples on both objectives, of which sections/results.tex:18 restates those at 1e21 FLOPs,
    and the savings there behind the abstract's "69--83\\% less training compute than proportional mixing ... and
    26--38\\% less than the log-linear baseline" (sections/abstract.tex:1).
    """
    multiples = values["multiples"].sort_values("compute_flops")
    printed = {"uncheatable": PRINTED_MULTIPLES, "obe_easy": PRINTED_OBE_EASY_MULTIPLES}
    for objective, baselines in printed.items():
        for baseline, row in baselines.items():
            rows = multiples[(multiples["objective"] == objective) & (multiples["baseline"] == baseline)]
            assert rows["multiple"].round(1).tolist() == row
    largest = multiples[multiples["compute_flops"] == LARGEST_SCALE]
    for baseline, saved in PRINTED_SAVINGS.items():
        multiple = largest.loc[largest["baseline"] == baseline, "multiple"]
        assert sorted(round(100 * (1 - 1 / value)) for value in multiple) == saved


def check_on_off_objective(values: dict[str, pd.DataFrame]) -> None:
    """Figure 12: the on-objective values equal tab:scaling-main's (sections/results.tex:41-44); sections/results.tex:62:
    "MARINER's and Olmix's mixtures also have lower loss than proportional mixing on the objective they were not
    optimized for, and on that objective MARINER's mixture has lower loss than Olmix's at every compute scale"; and its
    caption (:67): "MARINER outperforms Olmix both on- and off-objective"."""
    tracks = values["tracks"].sort_values("compute_flops")
    on_objective = tracks[tracks["on_objective"]]
    for (objective, method), printed in PRINTED_ON_OBJECTIVE.items():
        rows = on_objective[(on_objective["objective"] == objective) & (on_objective["method"] == method)]
        first = rows.iloc[0]
        drawn = [first["mean_bpb"], first["sd_bpb"], *rows["mean_bpb"].iloc[1:]]
        assert [f"{value:.3f}" for value in drawn] == printed
    loss = tracks.pivot_table(
        index=["objective", "compute_flops"], columns=["method", "on_objective"], values="mean_bpb"
    )
    proportional = loss[(Method.PROPORTIONAL.value, True)]
    for method in (Method.OLMIX.value, Method.MARINER.value):
        assert (loss[(method, False)] < proportional).all()
    for on in (True, False):
        assert (loss[(Method.MARINER.value, on)] < loss[(Method.OLMIX.value, on)]).all()


def check_component_tradeoffs(values: dict[str, pd.DataFrame]) -> None:
    """Figure 14: on OlmoBaseEval Easy, each All bar is the change of the mean over the 51 tasks, the task-weighted
    mean of the group bars (its caption, sections/analysis.tex:17: "All is the aggregate"); and the rows that
    sections/analysis.tex:8 names (``TRADEOFF_ROWS``). ``check_component_tradeoffs_against_the_tables`` checks
    Uncheatable's All."""
    bars = values["bars"]
    obe_easy = bars[(bars["objective"] == "obe_easy") & (bars["item"] != ALL_TASKS)]
    for (panel, method), rows in obe_easy.groupby(["panel", "method"]):
        everything = bars[(bars["panel"] == panel) & (bars["method"] == method) & (bars["item"] == ALL_TASKS)]
        weighted = np.average(rows["delta_bpb"], weights=rows["tasks"])
        assert everything["delta_bpb"].iloc[0] == pytest.approx(weighted, rel=0, abs=AGGREGATE_TOLERANCE)
    change = bars.set_index(["objective", "proposal_objective", "method", "item"])["delta_bpb"]
    mariner, olmix = Method.MARINER.value, Method.OLMIX.value
    for objective, rows in TRADEOFF_ROWS.items():
        subset = bars.loc[
            (bars["objective"] == objective) & (bars["proposal_objective"] != objective), "proposal_objective"
        ]
        (proposal,) = subset.unique()
        for row in rows:
            assert change[(objective, objective, mariner, row)] >= 0  # the full objective does not improve it
            assert change[(objective, proposal, mariner, row)] < change[(objective, proposal, olmix, row)] < 0
        for method in (mariner, olmix):
            assert change[(objective, proposal, method, ALL_TASKS)] > 0


def check_component_tradeoffs_against_the_tables(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """Figure 14's caption: "All is the aggregate". Each Uncheatable All bar, the change of the runs' recorded
    aggregate, equals its component bars weighted by the tasks table's byte shares, as the dataset records the
    aggregate: the shares as printed, which sum to 1 + 2.1e-8. And its Uncheatable bars measure from Table 2's
    proportional mean at 3e18 FLOPs (its caption, sections/results.tex:28: "mean $\\pm$ std over eleven proportional
    runs"), printed as 1.038."""
    bars = values["bars"]
    objective = objective_from_tasks(release_tasks(snapshot), "uncheatable")
    weights = pd.Series(objective.weights, index=list(objective.tasks))
    uncheatable = bars[bars["objective"] == "uncheatable"]
    for _, rows in uncheatable.groupby(["panel", "method"]):
        change = rows.set_index("item")["delta_bpb"]
        weighted = float(change.loc[weights.index] @ weights)
        assert change.loc[ALL_TASKS] == pytest.approx(weighted, rel=0, abs=AGGREGATE_TOLERANCE)
    table = scaling_main_table(snapshot).loc["Proportional"]
    proportional = table[("uncheatable", REPEATED_SCALE, Statistic.MEAN)]
    assert f"{proportional:.3f}" == PRINTED_ON_OBJECTIVE[("uncheatable", "proportional")][0]
    baselines = uncheatable.loc[uncheatable["item"] == ALL_TASKS, "proportional_bpb"]
    np.testing.assert_allclose(baselines, proportional, rtol=0, atol=AGGREGATE_TOLERANCE)


def check_domain_repetition(values: dict[str, pd.DataFrame]) -> None:
    """sections/analysis.tex:29, :33. Both scales put each minimum at the same grid share. The five matched
    proxies span the printed 1% intervals from 1.4-2.9 FLAN epochs to 9.6-12.1 FineMath epochs."""
    curves = values["curves"]
    pairs = curves[curves["domain"].isin([FLAN.domain, FINEMATH.domain])]
    minima = pairs.loc[pairs.groupby(["domain", "scale"])["bpb"].idxmin()]
    assert (minima["excess_bpb"] == 0).all()
    shares = minima.pivot(index="domain", columns="scale", values="share")
    np.testing.assert_array_equal(shares[PROXY], shares[TARGET])
    target_epochs = minima[minima["scale"] == TARGET].set_index("domain")["epochs"]
    assert {domain: f"{epochs:.1f}" for domain, epochs in target_epochs.items()} == PRINTED_MINIMUM_EPOCHS
    assert round(target_epochs[FINEMATH.domain] / target_epochs[FLAN.domain]) == PRINTED_EPOCH_RATIO
    intervals = values["intervals"].set_index("domain")
    assert intervals.index.tolist() == ["instruction", "rcqa", "arxiv", "starcoder", "finemath"]
    assert intervals.loc[[FLAN.domain, FINEMATH.domain], ["low", "high"]].round(1).values.tolist() == [
        [1.4, 2.9],
        [9.6, 12.1],
    ]
    for domain, interval in intervals.iterrows():
        proxy = curves[(curves["domain"] == domain) & (curves["scale"] == PROXY)].sort_values("epochs")
        edge_bpb = np.interp(interval[["low", "high"]].to_numpy(float), proxy["epochs"], proxy["bpb"])
        np.testing.assert_allclose(edge_bpb, 1.01 * proxy["bpb"].min(), rtol=1e-12)


def check_mixture_epochs(values: dict[str, pd.DataFrame]) -> None:
    """Figure 9: "Proportional mixing trains on every bucket for 0.9 epochs" (its caption, sections/surrogate.tex:166),
    and the largest number each column prints equals the paper's."""
    assert {epoch_text(epochs) for epochs in values["proportional"]["epochs"]} == {PRINTED_PROPORTIONAL_EPOCHS}
    largest = values["epochs"].groupby(["objective", "column"])["epochs"].max()
    assert {key: epoch_text(epochs) for key, epochs in largest.items()} == PRINTED_EPOCH_MAXIMA


def check_scale_transfer(values: dict[str, pd.DataFrame]) -> None:
    """Figure 16's printed correlations; its caption (sections/analysis.tex:44): "MARINER's proposal beats every swarm
    mixture at all three proxy settings", which sections/analysis.tex:51 extends to "every baseline"; and
    sections/analysis.tex:56: "the best swarm mixture at Qwen3 360M/1.6B still ranks second of 280 at Llama 200M/6B"."""
    pairs = values["pairs"].set_index(["source", "target"])
    printed = {pair: (f"{row['pearson']:.2f}", f"{row['spearman']:.2f}") for pair, row in pairs.iterrows()}
    assert printed == PRINTED_TRANSFER_CORRELATIONS
    designs = values["designs"].pivot(index=RUN_LABEL, columns="setting", values="bpb")
    ranks = values["designs"].pivot(index=RUN_LABEL, columns="setting", values="rank")
    proposals = values["proposals"].pivot(index="method", columns="setting", values="bpb")
    assert len(designs) == TRANSFER_DESIGNS
    others = proposals.drop(index=Method.MARINER.value)
    for setting, design_bpb in designs.items():
        mariner = proposals.at[Method.MARINER.value, str(setting)]
        assert mariner < design_bpb.min()
        assert mariner < others[setting].min()
    best = designs["qwen3_360m_1p6b"].idxmin()
    assert ranks.loc[best, "llama_200m_6b"] == PRINTED_BEST_TRANSFER_RANK


def check_r2_vs_snr(values: dict[str, pd.DataFrame]) -> None:
    """Figure 17's caption (sections/analysis.tex:72): "labels identify tasks with negative Olmix $R^2$". The redraw
    labels the paper's three tasks."""
    points = values["points"]
    assert set(points.loc[points["labeled"], "name"]) == LABELED_TASKS


def check_frontier(values: dict[str, pd.DataFrame]) -> None:
    """Figure 18, sections/analysis.tex:84, :88. Correlations score each column's best 30 on the frozen bank.
    MARINER is mostly pessimistic in each column and ranks arXiv physics and SciQ in opposite directions."""
    correlation = values["spearman"].pivot(index="column", columns="model", values="spearman")
    for column, pair in PRINTED_FRONTIER_SPEARMAN.items():
        assert tuple(round(correlation.at[column, model], 2) for model in ("mariner", "olmix")) == pair
    snr = values["columns"].set_index("column")["snr"]
    assert {column: round(snr[column]) for column in PRINTED_FRONTIER_SNR} == PRINTED_FRONTIER_SNR
    points = values["points"]
    best = points[points["best"]]
    assert (best.groupby(["column", "model"]).size() == FRONTIER_MIXTURES).all()
    mariner = best[best["model"] == Method.MARINER]
    pessimistic = mariner["predicted"] > mariner["measured"]
    assert (pessimistic.groupby(mariner["column"]).mean().to_numpy(float) > 0.5).all()


def check_frontier_context(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """sections/analysis.tex:84 ties the grey points to Figure 6C/F, by parent objective even for components.
    Both objective columns also draw Figure 6's exact released predictions, including Olmix's benchmark fit."""
    table = read_table(snapshot, "fits_model_predictions")
    points = values["points"]
    for column in values["columns"].itertuples():
        objective = table[table["objective"] == column.objective]
        best_swarm = objective.loc[objective["evaluation"] == "oof", "measured_bpb"].min()
        held = objective[objective["evaluation"] == "heldout"]
        below = set(held.loc[held["measured_bpb"] < best_swarm, EXPOSURE_ID])
        shown = points[points["column"] == column.column]
        for model, rows in shown.groupby("model"):
            best = rows.loc[rows["best"], EXPOSURE_ID]
            grey = set(rows.loc[~rows["best"], EXPOSURE_ID])
            # Four arXiv scores were added to the public table after the frozen evaluation.
            assert grey <= below.difference(best)
            missing = below - set(rows[EXPOSURE_ID])
            assert len(missing) == (4 if column.column == "arXiv physics" else 0)
            if pd.isna(column.task_id):
                model_id = {
                    "mariner": "weibull_softplus_unscaled@kappa_floor_link_flat15_nocap",
                    "olmix": "olmix_loglinear_taskwise",
                }[str(model)]
                reference = held[held["model"] == model_id].set_index(EXPOSURE_ID)
                assert set(best) == set(reference.nsmallest(FRONTIER_MIXTURES, "measured_bpb").index)
                np.testing.assert_array_equal(rows["predicted"], reference.loc[rows[EXPOSURE_ID], "predicted_bpb"])


def check_extrapolation_residuals(values: dict[str, pd.DataFrame]) -> None:
    """Figure 19's caption (sections/analysis.tex:96): "MARINER overestimates SciQ loss more for held-out mixtures
    farther from the swarm, whereas arXiv physics shows no comparable overestimate". SciQ's residual, measured minus
    predicted, falls with the distance by least squares, and its median over the farther half of the mixtures lies
    below its median over the nearer half; arXiv physics's slope is under a tenth of SciQ's in magnitude, and none of
    its residuals reaches SciQ's median over the farther half. A distance is a total variation, in [0, 1]."""
    residuals = values["residuals"]
    assert residuals.groupby("component").size().to_dict() == EXTRAPOLATION_POINTS
    assert residuals["distance"].between(0.0, 1.0).all()
    slope, near, far = {}, {}, {}
    for component, rows in residuals.groupby("component"):
        slope[component] = np.polyfit(rows["distance"], rows["residual"], 1)[0]
        farther = rows["distance"] > rows["distance"].median()
        near[component] = rows.loc[~farther, "residual"].median()
        far[component] = rows.loc[farther, "residual"].median()
    assert slope["SciQ"] < 0
    assert abs(slope["arXiv physics"]) < SLOPE_RATIO * abs(slope["SciQ"])
    assert far["SciQ"] < near["SciQ"]
    assert residuals.loc[residuals["component"] == "arXiv physics", "residual"].min() > far["SciQ"]


def check_downsampling_by_budget(values: dict[str, pd.DataFrame]) -> None:
    """Figure 25's caption (sections/appendix.tex:504): "At every token budget $D$, the minimum moves to a smaller
    StarCoder fraction at each step of downsampling from half the target's repetition to four times it", with the full
    StarCoder pool added; and sections/appendix.tex:499: "the full pool and the subsets at up to a quarter of the
    target's repetition put the minimum at StarCoder fractions of 0.8 to 1" (``MILD_MINIMUM_SHARES``)."""
    minima = values["minima"]
    assert minima.groupby("train_tokens").size().tolist() == [7, 7, 7, 7]
    low, high = MILD_MINIMUM_SHARES
    for _, rows in minima.groupby("train_tokens"):
        rows = rows.sort_values("support_order")
        mild = rows["epoch_multiplier"].isna() | (rows["epoch_multiplier"] <= MILD_REPETITION)  # NaN: the full pool
        assert mild.sum() == 3
        assert rows.loc[mild, "share"].between(low, high).all()
        assert (np.diff(rows.loc[~mild, "share"].to_numpy()) < 0).all()


def check_downsampling_by_repetition(values: dict[str, pd.DataFrame]) -> None:
    """Figure 26: its legends' minimizing StarCoder epochs (``PRINTED_REPLAY_EPOCHS``), and its caption
    (sections/appendix.tex:513): "Larger token budgets generally favor more repetition, although the shift is not
    monotone at every degree of downsampling" (``REPLAY_EPOCH_FALLS``)."""
    printed, falls = {}, []
    for multiplier, rows in values["minima"].groupby("epoch_multiplier"):
        epochs = rows.sort_values("train_tokens")["epochs"].to_numpy()
        printed[multiplier] = [f"{value:.1f}" for value in epochs]
        falls += [(multiplier, int(step)) for step in np.flatnonzero(np.diff(epochs) < 0)]
    assert printed == PRINTED_REPLAY_EPOCHS
    assert falls == REPLAY_EPOCH_FALLS


def check_two_phase_points(values: dict[str, pd.DataFrame]) -> None:
    """What Figures 20 and 29 share (``PRINTED_PROPORTIONAL_MIXTURE`` to ``FITTED_PATH_POINTS``): their proportional
    mixture, the 28 blocks measured on five fresh paired seeds, the paths' shared start, the 3.8% pool whose blocks
    are the points of the path that adds tokens, and the two other paths' fitted points beyond the start. And the
    blocks that stay positive after Holm correction: sections/analysis.tex:119's "only at our largest token budget
    with the three smallest StarCoder subsets", which sections/appendix_analysis.tex:301 words as "only at the longest
    budget and only with StarCoder repeated at least as often as in the target run"."""
    blocks, paths = values["blocks"], values["paths"]
    share = values["proportional"]["share"].iloc[0]
    assert (f"{100 * share:.1f}", f"{100 * (1 - share):.1f}") == PRINTED_PROPORTIONAL_MIXTURE
    assert len(blocks) == CURRICULA_BLOCKS
    assert (blocks["pairs"] == BLOCK_PAIRS).all()
    starts = paths.sort_values("compute_flops").groupby("path").first()
    assert len(starts) == len(ComputePath)
    assert starts["cell_id"].nunique() == 1
    start = starts.iloc[0]
    assert (parameters_label(start["total_parameters"]), f"{start['train_tokens'] / 1e9:.1f}B") == PRINTED_PATH_START
    target = blocks[blocks["epoch_multiplier"] == TARGET_REPETITION].sort_values("train_tokens")
    assert set(target["support_label"]) == {PRINTED_TARGET_SUPPORT}
    tokens = paths[paths["path"] == ComputePath.TOKENS].sort_values("train_tokens")
    for column in ("reduction_bpb", "gain_bpb"):
        np.testing.assert_array_equal(tokens[column], target[column])
    assert (~paths["measured"]).groupby(paths["path"]).sum().to_dict() == FITTED_PATH_POINTS
    assert (paths.loc[paths["measured"], "pairs"] == BLOCK_PAIRS).all()
    positive = (blocks["train_tokens"] == blocks["train_tokens"].max()) & (blocks["epoch_multiplier"] >= 1.0)
    assert blocks["holm_positive"].equals(positive)
    scarcest = sorted(blocks["support_order"].unique())[-SIGNIFICANT_SUBSETS:]
    assert set(blocks.loc[positive, "support_order"]) == set(scarcest)


def check_gain_growth(paths: pd.DataFrame) -> None:
    """sections/analysis.tex:119: the two-phase gain "grew with training tokens, not with model size", as the figures
    draw it: it rises with compute along the path that adds tokens, and along the path that adds parameters it stays
    below that path's gain at each larger compute and falls from the first larger model to the largest."""
    gains = {
        path: rows.sort_values("compute_flops")["drawn_gain_bpb"].to_numpy() for path, rows in paths.groupby("path")
    }
    tokens, parameters = gains[ComputePath.TOKENS], gains[ComputePath.PARAMETERS]
    assert (np.diff(tokens) > 0).all()
    assert (parameters[1:] < tokens[1:]).all()
    assert parameters[-1] < parameters[1]


def check_curricula(values: dict[str, pd.DataFrame]) -> None:
    """Figure 20 and sections/analysis.tex:119, beside ``check_two_phase_points``:

    - "Choosing the mixture mattered far more than adding a second phase": every reduction from proportional mixing
      that the figure draws exceeds every two-phase gain it draws;
    - "its gain grew with training tokens, not with model size" (``check_gain_growth``);
    - sections/appendix_analysis.tex:303: "Figure~\\ref{fig:curricula} shows such gains as zero": it draws each gain
      below zero at zero, and some blocks' gains are below zero.
    """
    check_two_phase_points(values)
    blocks, paths = values["blocks"], values["paths"]
    for points in (blocks, paths):
        np.testing.assert_array_equal(points["drawn_gain_bpb"], points["gain_bpb"].clip(lower=0.0))
    assert (blocks["gain_bpb"] < 0).any()
    reductions = pd.concat([blocks["reduction_bpb"], paths["reduction_bpb"]])
    assert reductions.min() > pd.concat([blocks["drawn_gain_bpb"], paths["drawn_gain_bpb"]]).max()
    check_gain_growth(paths)


def check_curricula_measured(values: dict[str, pd.DataFrame]) -> None:
    """Figure 29 and sections/appendix_analysis.tex:301-317, beside ``check_two_phase_points``:

    - its caption (:308): "B and D show the two-phase gains as measured, including those below zero, with 95\\%
      paired-$t$ intervals over five fresh seeds": the drawn gains are the measured ones, some below zero, each inside
      its interval;
    - :301: "At 7.4B tokens the gain increases across all six downsampled subsets, and none of the four full-corpus
      blocks has a positive mean gain";
    - :303: the selected schedule's "gain can be negative, as it is at the three largest values of $S/D$": at the longest
      budget, the gains below zero are those of the three pools with the most StarCoder per training token
      (``NEGATIVE_POOLS``);
    - :317, on panel B: "the fitted gain grew with tokens at a fixed model size but not with model size at a fixed
      number of tokens" (``check_gain_growth``; B draws the fresh-seed gains along the path that adds tokens, and
      ``check_matched_compute_sweep`` checks the fitted ones), along paths "up to $6.5\\times10^{18}$ FLOPs" whose
      parameters reach "1.2B", across the sweep's "ten cells".
    """
    check_two_phase_points(values)
    blocks, paths = values["blocks"], values["paths"]
    for points in (blocks, paths):
        np.testing.assert_array_equal(points["drawn_gain_bpb"], points["gain_bpb"])
    assert (blocks["gain_bpb"] < 0).any()
    assert ((blocks["low_bpb"] < blocks["gain_bpb"]) & (blocks["gain_bpb"] < blocks["high_bpb"])).all()
    longest = blocks[blocks["train_tokens"] == blocks["train_tokens"].max()].sort_values("support_order")
    subsets = longest[longest["epoch_multiplier"].notna()].sort_values("epoch_multiplier")
    assert len(subsets) == 6
    assert (np.diff(subsets["gain_bpb"]) > 0).all()
    full_pool = blocks[blocks["epoch_multiplier"].isna()]
    assert len(full_pool) == 4
    assert (full_pool["gain_bpb"] <= 0).all()
    negative = [True] * NEGATIVE_POOLS + [False] * (len(longest) - NEGATIVE_POOLS)
    assert (longest["gain_bpb"] < 0).tolist() == negative
    check_gain_growth(paths)
    assert f"{paths['compute_flops'].max():.2g}" == PRINTED_LARGEST_COMPUTE
    parameters = paths.loc[paths["path"] == ComputePath.PARAMETERS, "total_parameters"]
    assert f"{parameters.max() / 1e9:.1f}B" == PRINTED_LARGEST_MODEL
    assert paths["cell_id"].nunique() == MATCHED_CELLS


def check_matched_compute_sweep(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """sections/appendix_analysis.tex:317 on the matched-compute sweep, whose fitted surfaces give Figure 29B's hollow
    points:

    - "the fitted gain grew with tokens at a fixed model size but not with model size at a fixed number of tokens": the
      fitted surfaces' gains rise along the path that adds tokens, and every larger model's lies below the
      210M-parameter model's;
    - "A cell went to a fresh-seed test only if its first 23 schedules gave a single-seed gain of at least 0.005 BPB.
      Only the cell with the most tokens qualified, and its selected two-phase schedule beat its selected single-phase
      mixture in all eight fresh paired seeds."
    """
    cells = read_table(snapshot, MATCHED_TABLE)
    assert set(cells["cell_id"]) == set(values["paths"]["cell_id"])
    memberships = cells["track_memberships"].map(ast.literal_eval)
    fitted = {}
    for path in ComputePath:
        rows = cells[memberships.map(lambda on, path=path: path in on)].sort_values("compute_flops")
        fitted[path] = rows["fitted_gain_tied_minus_untied_bpb"].to_numpy()
    assert (np.diff(fitted[ComputePath.TOKENS]) > 0).all()
    parameters = fitted[ComputePath.PARAMETERS]
    assert (parameters[1:] < parameters[0]).all()
    assert cells["confirmation_eligible"].equals(cells["stage1_policy_class_gain_bpb"] >= FRESH_SEED_GAIN)
    (qualified,) = cells.loc[cells["confirmation_eligible"], "cell_id"]
    assert cells.set_index("cell_id")["materialized_tokens"].idxmax() == qualified
    pairs = read_table(snapshot, CONFIRMATION_TABLE)
    assert set(pairs["cell_id"]) == {qualified}
    assert len(pairs) == pairs["pair_seed"].nunique() == CONFIRMATION_PAIRS
    assert (pairs["gain_tied_minus_untied_bpb"] > 0).all()


def proportional_bpb(sweep: StarcoderSweep) -> float:
    """The loss of the sweep's one run at the proportional weight, which the paper prints as 3.6\\% StarCoder."""
    (bpb,) = (
        bpb
        for share, bpb in zip(sweep.shares, sweep.bpb, strict=True)
        if f"{100 * share:.1f}" == PRINTED_PROPORTIONAL_SHARE
    )
    return float(bpb)


def check_curricula_gain_sizes(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """sections/appendix_analysis.tex:313 and :315 size the three gains of Figure 29D that stay positive after Holm
    correction, those of the longest budget at one, two and four times the target's repetition:

    - the gains are "0.9\\% to 1.5\\% of the loss of the selected single-phase mixtures", ``starcoder_curricula``'s
      fresh-seed means;
    - "a single run at the proportional weight of 3.6\\% StarCoder measured 0.22, 0.17, and 0.11 BPB above the selected
      single-phase mixtures", and the gains are "3\\% to 12\\%" of that. The run is the one at that weight in each
      block's single-phase sweep (``replay_sweeps``); the 1x sweep's comes from the full pool, since the weight covers
      less than one epoch of the 1x subset;
    - scaling laws of Table 14's form, fitted to each pool's selected single-phase mixtures at the four token budgets
      by their training FLOPs, "reach the losses of the three selected schedules at 1.15, 1.20, and 1.19 times the
      tokens", the "at most 20\\% longer" of sections/analysis.tex:119;
    - the proportional run "would need more than seven times the tokens to reach the selected single-phase mixtures'
      losses, even if its loss kept falling at its rate per doubling from 3.9B to 7.4B tokens";
    - the schedules' StarCoder shares during the decay, and the change of C4 BPB between the mean losses of each
      selected pair at its last step (``starcoder_transition``). The dataset holds those means and not their five
      pairs, so the interval of the 0.028, "95\\% CI 0.027 to 0.030", is not checked.
    """
    blocks = values["blocks"]
    confirmed = blocks[blocks["holm_positive"]].sort_values("epoch_multiplier")
    assert confirmed["epoch_multiplier"].tolist() == CONFIRMED_REPETITIONS
    gains = confirmed["gain_bpb"].to_numpy()
    assert [f"{gain:.3f}" for gain in gains] == PRINTED_SCHEDULE_GAINS
    curricula = read_table(snapshot, CURRICULA_TABLE)
    sweeps = {(replay.support_id, replay.sweep.train_tokens): replay.sweep for replay in replay_sweeps(snapshot)}
    pair_means = transition_rows(read_table(snapshot, TRANSITION_TABLE), PAIR_MEANS, PAIR_MEAN_COLUMNS)
    c4_means = pair_means[pair_means["metric"] == C4_METRIC]
    single_phase, gaps, multiples, proportional_multiples, decay_shares, c4_changes = [], [], [], [], [], []
    for pool in confirmed["support_id"]:
        budgets = curricula[curricula["support_id"] == pool].sort_values("materialized_tokens")
        tokens = budgets["materialized_tokens"].to_numpy(float)
        single = budgets["fresh_tied_mean_bpb"].to_numpy(float)
        pool_sweeps = [sweeps[pool, budget] for budget in tokens]
        compute = np.array([sweep.compute_flops for sweep in pool_sweeps])
        proportional = np.array([proportional_bpb(sweep) for sweep in pool_sweeps])
        longest = budgets.iloc[-1]
        single_phase.append(single[-1])
        gaps.append(proportional[-1] - single[-1])
        multiples.append(fit_scaling_law(compute, single).compute_at(longest["fresh_untied_mean_bpb"]) / compute[-1])
        fall_per_doubling = (proportional[-2] - proportional[-1]) / math.log2(tokens[-1] / tokens[-2])
        proportional_multiples.append(2 ** (gaps[-1] / fall_per_doubling))
        decay_shares.append(longest["untied_p1"])
        schedule = np.isclose(c4_means["p0"], longest["untied_p0"]) & np.isclose(c4_means["p1"], longest["untied_p1"])
        (last,) = c4_means[schedule & (c4_means["step"] == longest["total_steps"] - 1)].itertuples()
        c4_changes.append(last.switched_mean - last.tied_mean)
    loss_shares = 100 * gains / np.array(single_phase)
    assert (f"{loss_shares.min():.1f}", f"{loss_shares.max():.1f}") == PRINTED_LOSS_SHARES
    assert [f"{gap:.2f}" for gap in gaps] == PRINTED_PROPORTIONAL_GAPS
    gap_shares = 100 * gains / np.array(gaps)
    assert (f"{gap_shares.min():.0f}", f"{gap_shares.max():.0f}") == PRINTED_GAP_SHARES
    assert [f"{multiple:.2f}" for multiple in multiples] == PRINTED_TOKEN_MULTIPLES
    assert min(proportional_multiples) > PROPORTIONAL_TOKEN_MULTIPLE
    assert [f"{100 * share:.0f}" for share in decay_shares] == PRINTED_DECAY_SHARES
    assert f"{c4_changes[0]:.3f}" == PRINTED_C4_RISE
    assert f"{max(abs(change) for change in c4_changes[1:]):.3f}" == PRINTED_C4_CHANGE


def check_switch_smoothing(values: dict[str, pd.DataFrame]) -> None:
    """Figure 30: its caption's switch, baseline step and seeds (``SWITCH_SHARES`` to ``RAMP_PAIRS``);
    sections/appendix_analysis.tex:366: the PL and C4 gaps "move monotonically to their new levels", each step up to
    the 95% interval of the point it reaches; and sections/appendix_analysis.tex:375: no ramp's interval lies above
    zero, ramps of up to 512 steps change the mean by at most 0.0005, and the three ramps of ``RAISING_RAMP_WIDTHS``
    raise final programming-languages BPB in every seed, with intervals below zero."""
    switch = values["switch"].iloc[0]
    assert (switch["p0"], switch["p1"]) == SWITCH_SHARES
    assert SWITCH_POOL in switch["label"].split()
    assert switch["label"].endswith(f"vs tied {DECAY_START * switch['p0'] + (1 - DECAY_START) * switch['p1']:.2f}")
    assert switch["lr_state"] == SWITCH_LR_STATE
    assert switch["switch_step"] - switch["baseline_step"] == SWITCH_BASELINE_LEAD
    assert switch["pairs"] == SWITCH_PAIRS
    for _, rows in values["gaps"].groupby("metric"):
        rows = rows.sort_values("lag")
        change = rows["gap_change_bpb"].to_numpy()
        steps = np.sign(change[-1] - change[0]) * np.diff(change)
        assert (steps >= -rows["half_width_bpb"].to_numpy()[1:]).all()
    ramps = values["ramp_gains"]
    assert len(ramps) == TESTED_RAMPS
    assert (ramps["pairs"] == RAMP_PAIRS).all()
    assert (ramps["low_bpb"] <= 0).all()
    narrow = ramps["width"] <= NARROW_RAMP_WIDTH
    assert (ramps.loc[narrow, "gain_bpb"].abs() <= NARROW_RAMP_CHANGE).all()
    raising = ramps[ramps["worse_in"] == ramps["pairs"]]
    assert tuple(raising["width"].astype(int)) == RAISING_RAMP_WIDTHS
    assert (raising["high_bpb"] < 0).all()


def check_ramp_schedules(values: dict[str, pd.DataFrame]) -> None:
    """Figure 31's caption (sections/appendix_analysis.tex:381): "Smoothing keeps StarCoder's total exposure and moves
    some of it from just after the start of the learning-rate decay to just before it"; each line gives "the StarCoder
    share of each mixture block of 2,048 sequences (16 training steps), as the data loader allocated it", a whole number
    of sequences per block, which the design's weights are not; "All ramps are centered on the start of the decay,
    80\\% of the way through training." Every plotted schedule puts the same number of StarCoder sequences in its full
    blocks and rises from 0 to the 0.28 of sections/appendix_analysis.tex:375. At every data seed each ramp's StarCoder
    total equals the abrupt switch's, and a wider ramp draws more of it before the decay. Each plotted ramp runs from
    half its width before the decay to half its width after it."""
    training = values["training"].iloc[0]
    decay = training["decay_step"]
    assert decay / training["total_steps"] == DECAY_START
    assert training["steps_per_block"] == BLOCK_STEPS
    schedules = values["schedules"]
    sequences = schedules["share"].to_numpy() * BLOCK_SEQUENCES
    assert np.array_equal(sequences, np.round(sequences))
    # The plotted form of the totals claim: every schedule puts as many StarCoder sequences in its full blocks.
    full_blocks = set()
    for _, rows in schedules.groupby("arm"):
        rows = rows.sort_values("stage")
        shares = rows["share"].to_numpy()
        assert shares[0] == 0.0
        assert f"{shares[-1]:.2f}" == PRINTED_DECAY_SHARE
        blocks = (rows["end_step"] - rows["start_step"]).to_numpy() // training["steps_per_block"]
        full_blocks.add(float(np.sum(blocks * shares * BLOCK_SEQUENCES)))
    assert len(full_blocks) == 1
    for _, rows in values["totals"].groupby("data_seed"):
        abrupt = rows["ramp_width"].isna()
        assert abrupt.sum() == 1
        assert (rows["starcoder_sequences"] == rows.loc[abrupt, "starcoder_sequences"].iloc[0]).all()
        before = rows.sort_values("ramp_width", na_position="first")["before_decay"].to_numpy()
        assert before[0] == 0
        assert (np.diff(before) > 0).all()
    for _, rows in values["schedules"].groupby("arm"):
        starts = rows.sort_values("stage")["start_step"].to_numpy()
        half = np.nan_to_num(rows["ramp_width"].iloc[0]) / 2
        assert (starts[1], starts[-1]) == (decay - half, decay + half)


def learning_curve_cells(values: dict[str, pd.DataFrame], objective: str, model: Method) -> pd.DataFrame:
    curves = values["learning_curves"]
    rows = curves[(curves["objective"] == objective) & (curves["model"] == model.value)]
    return rows.sort_values("mixtures").set_index("mixtures")


def check_learning_ablations(values: dict[str, pd.DataFrame]) -> None:
    """Figure 22's caption (sections/appendix.tex:466): ten draws per band, and "MARINER's ablations select mixtures
    with similar regret, although they rank mixtures with different accuracy" (``WORSE_RANKING_ABLATIONS``)."""
    curves = values["learning_curves"]
    assert (curves["draws"] == LEARNING_CURVE_DRAWS).all()
    assert not curves["constant_fit"].any()
    full = curves["mixtures"].max()
    for objective in OBJECTIVES:
        mariner = learning_curve_cells(values, objective, Method.MARINER).loc[full]
        for model in (Method.MARINER_CONVEX, Method.MARINER_ADDITIVE, Method.MARINER_BUCKET_THRESHOLDS):
            ablation = learning_curve_cells(values, objective, model).loc[full]
            assert ablation["low"] <= mariner["high"] and mariner["low"] <= ablation["high"]
        for model in WORSE_RANKING_ABLATIONS:
            ablation = learning_curve_cells(values, objective, model).loc[full]
            assert ablation["spearman_high"] < mariner["spearman_low"]


def check_learning_baselines(values: dict[str, pd.DataFrame]) -> None:
    """Figure 23: ten draws per band; released RegMix's constant fits (``CONSTANT_FIT_MIXTURES``), whose correlation
    is undefined (its caption, sections/appendix.tex:476: "their correlation is undefined"); and
    sections/appendix.tex:265 on the natural cubic spline (``FIRST_MIXTURES_AT_LEVEL``). At most swarm sizes
    Sedova et al.'s per-bucket law incurs several times MARINER's regret (sections/appendix.tex:326)."""
    curves = values["learning_curves"]
    assert (curves["draws"] == LEARNING_CURVE_DRAWS).all()
    constant = curves[curves["constant_fit"]]
    assert set(constant["model"]) == {Method.REGMIX_RELEASED.value}
    for objective in OBJECTIVES:
        sizes = constant.loc[constant["objective"] == objective, "mixtures"].sort_values().tolist()
        assert sizes == CONSTANT_FIT_MIXTURES
    assert constant["spearman"].isna().all()
    assert curves.loc[~curves["constant_fit"], "spearman"].notna().all()
    full = curves["mixtures"].max()
    for objective, level in SPEARMAN_LEVELS.items():
        for model, mixtures in FIRST_MIXTURES_AT_LEVEL.items():
            spearman = learning_curve_cells(values, objective, model)["spearman"]
            assert spearman[spearman >= level].index.min() == mixtures
        sedova = learning_curve_cells(values, objective, Method.SEDOVA)
        mariner = learning_curve_cells(values, objective, Method.MARINER)
        assert sedova.index.equals(mariner.index)
        assert (sedova["ratio"] > 2 * mariner["ratio"]).mean() > 0.5
        assert sedova.loc[full, "spearman"] < mariner.loc[full, "spearman"]
        spline = learning_curve_cells(values, objective, Method.SPLINE).loc[full, "spearman"]
        assert spline > learning_curve_cells(values, objective, Method.MARINER).loc[full, "spearman"]


def check_comparator_paths(values: dict[str, pd.DataFrame]) -> None:
    """sections/appendix.tex:484: at the endpoint of every baseline but Olmix, by the mean of its three trainer seeds,
    and at all ten midpoints, MARINER's prediction lies closer to the measured loss than the baseline's own."""
    curves = values["curves"].set_index(["objective", "path", "predictor", "position"])["predicted_bpb"]
    endpoints = values["endpoints"]
    measured_end = endpoints[endpoints["position"] == 1.0].groupby(["objective", "path"])["bpb"].agg(["mean", "size"])
    assert (measured_end["size"] == len(TRAINER_SEEDS)).all()
    midpoints = values["midpoints"].set_index(["objective", "path"])["bpb"]
    assert len(midpoints) == BLEND_MIDPOINTS
    for objective, path, measured in measured_end["mean"].reset_index().itertuples(index=False, name=None):
        own, mariner = curves[(objective, path, path)], curves[(objective, path, Method.MARINER.value)]
        closer_at_end = abs(mariner[1.0] - measured) < abs(own[1.0] - measured)
        assert closer_at_end == (path != Method.OLMIX.value)
        midpoint = midpoints[(objective, path)]
        assert abs(mariner[0.5] - midpoint) < abs(own[0.5] - midpoint)


def check_deletion_matrix(values: dict[str, pd.DataFrame]) -> None:
    """Figure 27 and sections/appendix_analysis.tex:104-121: the OlmoBaseEval Easy mean's two detectable removals and
    their printed T, its swarm-to-repeat ratio of 12.6, Holm's first-step threshold of 4.4, the two Common Crawl topic
    removals that move any task, and the paper figure's 24 annotated cells, 20 of them red. Its rows
    (``REMOVAL_ROWS``): each Common Crawl topic's row, labeled by the topic, with the topic's (H) bucket on the left and
    its (L) bucket on the right, by decreasing pool within each source."""
    cells = values["cells"]
    rows = values["rows"]
    names = cells.drop_duplicates(BUCKET_ID).set_index(BUCKET_ID)["bucket"]
    assert rows["source"].tolist() == [source for source, count in REMOVAL_ROWS.items() for _ in range(count)]
    topic_rows = rows[rows["source"] == COMMON_CRAWL]
    assert names[topic_rows["left"]].str.endswith(QUALITY_SIDES[0]).all()
    assert names[topic_rows["right"]].str.endswith(QUALITY_SIDES[1]).all()
    left_topics = names[topic_rows["left"]].str.removesuffix(QUALITY_SIDES[0]).to_numpy()
    assert (names[topic_rows["right"]].str.removesuffix(QUALITY_SIDES[1]).to_numpy() == left_topics).all()
    assert (topic_rows["label"].to_numpy() == left_topics).all()
    other_rows = rows[rows["source"] != COMMON_CRAWL]
    assert (other_rows["left"] == other_rows["right"]).all()
    assert rows.groupby("source", sort=False)["pool_tokens"].apply(lambda pools: pools.is_monotonic_decreasing).all()
    assert (cells.groupby("task").size() == REMOVALS).all()
    significant = cells[cells["significant"]]
    mean = significant[significant["task"] == values["summary"]["mean_task"].iloc[0]]
    assert dict(zip(mean["bucket"], (f"{t:.0f}" for t in mean["t"]), strict=True)) == PRINTED_MEAN_REMOVALS
    summary = values["summary"].iloc[0]
    assert f"{summary['mean_snr']:.1f}" == PRINTED_MEAN_SNR
    assert f"{summary['holm_first_step']:.1f}" == PRINTED_HOLM_THRESHOLD
    topics = significant[significant["source"] == COMMON_CRAWL]
    assert set(topics["bucket"]) == DETECTABLE_TOPIC_REMOVALS
    assert (len(significant), int((significant["t"] > 0).sum())) == (ANNOTATED_CELLS, RAISING_CELLS)


def check_swarm_support(values: dict[str, pd.DataFrame]) -> None:
    """sections/appendix_analysis.tex:219 and Figure 28's caption (``OUTSIDE_SUPPORT``): the buckets in which each
    MARINER proposal lies outside the swarm's sampled positive epochs, among the 280 swarm mixtures' dots at all 39
    buckets; the swarm's zero epochs (``ZERO_EPOCH_CELLS``), which cover every bucket; and the buckets in order of pool
    size."""
    swarm = values["swarm"]
    assert swarm["run"].nunique() == SWARM_FIT_RUNS
    assert len(swarm) == SWARM_FIT_RUNS * SWARM_BUCKETS
    zero = swarm[swarm["epochs"] == 0.0]
    assert len(zero) == ZERO_EPOCH_CELLS
    assert set(zero[BUCKET_ID]) == set(swarm[BUCKET_ID])
    ranges = values["ranges"]
    assert ranges["pool_tokens"].is_monotonic_decreasing
    proposals = values["proposals"]
    outside = {objective: set(rows.loc[rows["outside"], "bucket"]) for objective, rows in proposals.groupby("objective")}
    assert outside == OUTSIDE_SUPPORT


def check_comparator_paths_against_the_package(values: dict[str, pd.DataFrame], snapshot: Path) -> None:
    """Figure 24 draws the released path predictions. MARINER's equal the package's refit of the main swarm, and
    Olmix's its released per-task laws, at every blend w(s) = (1 - s) w_MARINER + s w_baseline of the trained
    proposals."""
    curves = values["curves"]
    for objective in OBJECTIVES:
        tasks = objective_from_tasks(release_tasks(snapshot), objective)
        swarm = release_swarm(snapshot, MAIN_SWARM, objective)
        fit = fit_objective(swarm, tasks, release_anchors(snapshot, MAIN_SWARM, objective))
        laws = released_olmix_laws(snapshot, objective)
        for path in values["paths"][values["paths"]["objective"] == objective].itertuples():
            start, end = (
                trained_counts(snapshot, mixture) / MIXTURE_BLOCK_SIZE
                for mixture in (path.start_mixture_id, path.end_mixture_id)
            )
            rows = curves[(curves["objective"] == objective) & (curves["path"] == path.path)]
            positions = np.sort(rows["position"].unique())
            blends = (1.0 - positions)[:, None] * start[None, :] + positions[:, None] * end[None, :]
            mariner = rows[rows["predictor"] == Method.MARINER.value].sort_values("position")["predicted_bpb"]
            np.testing.assert_allclose(fit.predict(blends), mariner, rtol=0, atol=PREDICTION_TOLERANCE)
            if path.path == Method.OLMIX.value:
                olmix = rows[rows["predictor"] == Method.OLMIX.value].sort_values("position")["predicted_bpb"]
                per_task = np.column_stack([law.predict(blends) for law in laws])
                np.testing.assert_allclose(per_task @ tasks.weights, olmix, rtol=0, atol=OLMIX_CURVE_TOLERANCE)


PAPER_CHECKS: dict[str, Callable[[dict[str, pd.DataFrame]], None]] = {
    "fig:pipeline": check_pipeline,
    "fig:epoch-matching": check_epoch_matching,
    "fig:b5": check_matched_compute_scaling,
    "fig:b6": check_olmix_capacity_failure,
    TERMS: check_mariner_terms,
    "fig:fit-quality": check_fit_quality,
    "fig:r6": check_learning_curves,
    "fig:proposal-predictions": check_proposal_predictions,
    "fig:mixture-epochs": check_mixture_epochs,
    "fig:r1": check_scaling_curves,
    "fig:accuracy": check_accuracy_vs_bpb,
    "fig:off-objective": check_on_off_objective,
    "fig:large-scale-target": check_large_scale_target,
    "fig:component-tradeoffs": check_component_tradeoffs,
    "fig:domain-repetition": check_domain_repetition,
    "fig:r3": check_scale_transfer,
    "fig:r7": check_r2_vs_snr,
    "fig:analysis-floor": check_frontier,
    "fig:analysis-extrapolation": check_extrapolation_residuals,
    "fig:curricula": check_curricula,
    "fig:a-fit-insample": check_fit_insample,
    "fig:a-learning-ablations": check_learning_ablations,
    "fig:a-learning-baselines": check_learning_baselines,
    "fig:a-comparator-paths": check_comparator_paths,
    "fig:b5a": check_downsampling_by_budget,
    "fig:a-downsampling": check_downsampling_by_repetition,
    "fig:a-deletion": check_deletion_matrix,
    "fig:a-support": check_swarm_support,
    "fig:a-curricula-sweeps": check_curricula_measured,
    "fig:a-switch-smoothing": check_switch_smoothing,
    "fig:a-ramp-schedules": check_ramp_schedules,
}


# The checks that compare a figure's values with other tables of the snapshot or the package's own fits.
SNAPSHOT_CHECKS: dict[str, tuple[Callable[[dict[str, pd.DataFrame], Path], None], ...]] = {
    "fig:component-tradeoffs": (check_component_tradeoffs_against_the_tables,),
    "fig:analysis-floor": (check_frontier_context,),
    "fig:fit-quality": (check_fit_bands,),
    "fig:a-fit-insample": (check_fit_bands,),
    "fig:a-comparator-paths": (check_comparator_paths_against_the_package,),
    "fig:a-curricula-sweeps": (check_curricula_gain_sizes, check_matched_compute_sweep),
}


def snapshot_view(snapshot: Path, label: str, root: Path) -> Path:
    """Expose only the indexed configs and the two input corrections documented in the release README."""
    index = pd.read_csv(snapshot / FIGURES_INDEX).set_index("label")
    configs = {config for config in index.loc[label, "configs"].split(";") if config not in INDEX_MARKERS}
    # 1ee93985216e omits the StarCoder sweep of Figure 15B and the training inputs of Figure 18's component fits.
    extras = {"fig:domain-repetition": ["starcoder"], "fig:analysis-floor": [f"swarm_{MAIN_SWARM}"]}
    configs.update(extras.get(label, ()))
    source = snapshot.resolve()
    (root / "data").mkdir(parents=True)
    (root / MANIFEST).symlink_to(source / MANIFEST)
    for config in configs:
        (root / "data" / config).symlink_to(source / "data" / config, target_is_directory=True)
    return root


@pytest.mark.data_integration
@pytest.mark.timeout(600)
@pytest.mark.parametrize("label", list(FIGURES))
def test_redraw_reproduces_the_paper(snapshot, label, tmp_path):
    """Redraw each PDF from its documented inputs and check the plotted quantities against the paper."""
    values = write_figure(FIGURES[label], snapshot_view(snapshot, label, tmp_path / "snapshot"), tmp_path).values
    PAPER_CHECKS[label](values)
    for check in SNAPSHOT_CHECKS.get(label, ()):
        check(values, snapshot)


@pytest.mark.data_integration
@pytest.mark.timeout(120)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_scaling_laws_match_the_released_compute_equivalence(snapshot, objective):
    """Figures 1 and 10 fit the baselines' ladder laws that ladder_compute_equivalence releases."""
    laws = scaling_values(snapshot, objective)["laws"].set_index("method")
    equivalence = read_table(snapshot, "ladder_compute_equivalence")
    released = equivalence[equivalence["objective"] == objective].drop_duplicates("baseline").set_index("baseline")
    for baseline in released.index:
        fitted = laws.loc[baseline, ["e", "a", "alpha"]].to_numpy(float)
        expected = released.loc[baseline, ["law_e", "law_a", "law_alpha"]].to_numpy(float)
        np.testing.assert_allclose(fitted, expected, rtol=0, atol=LAW_TOLERANCE)


@pytest.mark.data_integration
@pytest.mark.timeout(120)
def test_domain_repetition_fits_reproduce_the_released_olmix_fits(snapshot):
    """The Olmix fits to the matched proxies described in sections/analysis.tex:35 match domain_sweeps_olmix_fits."""
    sweeps = read_table(snapshot, "domain_sweeps")
    released = read_table(snapshot, "domain_sweeps_olmix_fits").set_index("domain")
    shares = np.linspace(0.0, 1.0, 101)
    weights = np.column_stack([shares, 1.0 - shares])
    for sweep in (FLAN, FINEMATH):
        proxy = matched_proxy(sweeps, sweep)
        fit_shares = proxy["share"].to_numpy()
        law = fit_log_linear(np.column_stack([fit_shares, 1.0 - fit_shares]), proxy["bpb"].to_numpy(), delta=0.02)
        fit = released.loc[sweep.domain]
        expected = np.exp(fit["log_c"]) + np.exp(
            weights @ fit[["coefficient_domain", "coefficient_web"]].to_numpy(float)
        )
        np.testing.assert_allclose(law.predict(weights), expected, rtol=0, atol=DOMAIN_FIT_TOLERANCE)
