"""
plot_correlation_map.py

Draws the correlation heatmap and/or dendrogram behind a select_features.py --method
dendrogram/hybrid run, straight from that run's own correlation-matrix csv output
(raw_features_avg_correlation_matrix.csv / boruta_confirmed_features_avg_correlation_matrix.csv
-- see boruta_confirmed_selection.py's _cluster_confirmed(), the shared clustering step that
writes it). Recomputes the EXACT same clustering that run's own cluster-cut used (1 - |Pearson
r| distance, average linkage by default -- pass --linkage if you ran with a different one)
directly from that saved correlation matrix, so the tree/ordering drawn here is identical to
the one select_features.py actually cut, not a fresh/different clustering on the same data.

Pass --selected-csv (the top_features_*.csv that run produced) to mark the representative
feature each cluster actually kept. What that highlight means depends on --cutoff-r/
--cutoff-n-features (below): with neither, --selected-csv features are the ones bolded/
coloured blue. With either one, the highlight switches to a different (and, combined with
--selected-only, more useful) question -- see their own help text.

Three mutually-exclusive views (default: both together):
  (default)          heatmap + dendrogram together, dendrogram panels on top/left of the grid.
  --dendrogram-only   just the tree, no heatmap at all -- one row per feature, far less dense.
  --heatmap-only      just the heatmap, no dendrogram panels -- rows/columns are still
                       reordered by the same clustering (so correlated features still group
                       together visually), the tree just isn't drawn alongside it.

Pass --selected-only (requires --selected-csv) to plot ONLY those selected features instead
of the full pool behind --corr-matrix -- e.g. just the ~100 kept representatives of a
~500+-feature engineered run, decluttering the figure completely. This reclusters fresh
from just that subset's own pairwise correlations (a valid correlation submatrix), so the
tree/ordering shown is specific to how those ~100 relate to EACH OTHER, not a pruned view of
the original ~500+-feature tree.

Pass --cutoff-r (a |Pearson r| threshold, e.g. 0.5 -- matching this pipeline's own
historical r_cutoff selection mode) to show which of whatever's actually plotted would
SURVIVE a real selection cut at that threshold: the tree is cut at that distance (exactly
like boruta_confirmed_selection.py's own r_cutoff cutoff_mode) and, from each resulting
cluster, the one medoid representative (same rule select_by_dendrogram() uses for a real
feature set) is bolded and coloured to match ITS OWN cluster's colour -- every other,
non-representative member of that same cluster (a redundant duplicate that would be
dropped) stays plain black. This replaces --selected-csv as the highlight rule whenever
--cutoff-r is given -- useful together with --selected-only, where every shown feature
already IS a selected representative, so plain selected-csv membership no longer
distinguishes anything, but this cutoff still does. On dendrogram views, this also draws a
red dotted vertical line at that cutoff distance, and every below-threshold cluster gets
its OWN colour (cycling through a validated categorical palette, matplotlib's default muted
grey above the threshold, as always) so you can see at a glance which cluster each bolded
"final" feature came from -- the same per-cluster colours carry over to heatmap-only/
combined labels too, even though those views don't draw the tree itself.

Pass --cutoff-n-features instead of --cutoff-r if you'd rather say how many final features
you want than pick a correlation strength -- cuts the tree to exactly that many clusters
(scipy fcluster, criterion="maxclust", matching boruta_confirmed_selection.py's own
n_features cutoff_mode) instead of at a fixed distance. Everything else (medoid highlight,
red dotted line, blue branches) works identically either way -- the two are mutually
exclusive, pick whichever you find more natural to reason about.

Every feature actually plotted is always individually labeled, however many there are.

On --heatmap-only and the combined default view, a thin feature-category colour strip (plus
a legend) also marks each feature as a Physical Property (bulk/thermodynamic -- heat of
atomization, density, melting point, etc.) or Periodic Table / Size (radii, group/period
number, valence electron counts, atomic weight, electronegativity, etc.) -- see
classify_feature_category() and the PHYSICAL_PROPERTIES/PERIODIC_TABLE_SIZE_PROPERTIES split
below. This is a separate colour channel from the --cutoff-r/--cutoff-n-features cluster
colours above (a strip, not label/branch text), so the two never collide even when both are
shown together. Pass --hide-property-category to turn it off.

Feature names are reformatted for display only (never for matching against --selected-csv,
which still uses the real column names): underscores become spaces and each word's first
letter is capitalised, e.g. "atomic_weight_A" -> "Atomic Weight A" -- only the first
character of each underscore-separated piece changes, so an existing embedded abbreviation
like "XD" in "atomic_weight_XD_sum" stays "XD" (-> "Atomic Weight XD Sum") rather than being
mangled to "Xd" the way Python's str.title() would.

Usage:
    python3 plot_correlation_map.py --corr-matrix raw_features_avg_correlation_matrix.csv \\
        --selected-csv top_features_raw_dendro_15.csv

    python3 plot_correlation_map.py --corr-matrix boruta_confirmed_features_avg_correlation_matrix.csv \\
        --selected-csv top_features_engineered_dendro_100.csv --dendrogram-only

    Declutter down to just the 100 selected engineered features, with a residual-correlation
    cutoff line at |r| = 0.5 (each below-threshold cluster its own colour, matching its
    bolded representative's label):
    python3 plot_correlation_map.py --corr-matrix boruta_confirmed_features_avg_correlation_matrix.csv \\
        --selected-csv top_features_engineered_dendro_100.csv --selected-only --cutoff-r 0.5 \\
        --dendrogram-only
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from scipy.spatial.distance import squareform

# compute_matrix.PROP_ORDER is the single source of truth for the 33 base elemental
# properties every descriptor column is built from (property + role/aggregation suffix,
# see compute_row_descriptors()) -- imported directly, same sys.path trick
# rank_confirmed_features.py already uses to reach a sibling pipeline-stage module, so the
# physical-property/periodic-table-size split below can never silently drift out of sync
# with the property list that actually produced --corr-matrix.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_preparation"))
from compute_matrix import PROP_ORDER  # noqa: E402

LINKAGE_METHOD = "average"  # matches boruta_confirmed_selection.py / select_features.py

# Diverging blue<->red pair with a neutral gray midpoint (correlation is a polarity
# measure: -1..0..+1), reused for the heatmap cmap and the --cutoff-r/-n-features line.
# CATEGORICAL_PALETTE is the same 8-hue categorical order from the dataviz skill's
# reference palette (dataviz/references/palette.md) -- already validated as a set (fixed
# adjacent-pair order, CVD-safe) -- reused here, in the SAME order, to colour each below-
# cutoff dendrogram cluster distinctly (cycling if there are more than 8 clusters, the same
# way scipy's own default dendrogram colouring cycles). No new colour needs separate
# validation; this is the published categorical order, not a fresh one.
DIVERGING_BLUE = "#2a78d6"
DIVERGING_RED = "#e34948"
DIVERGING_MID = "#f0efec"
SELECTED_COLOR = DIVERGING_BLUE
CATEGORICAL_PALETTE = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]
CHART_SURFACE = "#fcfcfb"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"

# Heatmap-only feature-category strip (--heatmap-only / combined view): a SEPARATE visual
# channel from the --cutoff-r/-n-features cluster colours above (a thin sidebar, not the
# label/branch colours), so the two never collide even when both are shown on the same
# figure. Two colours from the SAME validated categorical order, slots 1 and 2.
PHYSICAL_PROPERTY_COLOR = CATEGORICAL_PALETTE[0]  # blue
PERIODIC_SIZE_COLOR = CATEGORICAL_PALETTE[1]      # orange
UNCLASSIFIED_CATEGORY_COLOR = MUTED_INK

# Which of compute_matrix.PROP_ORDER's 33 base elemental properties are "physical property"
# (bulk/thermodynamic -- how the element behaves) vs "periodic table / size" (where it sits
# in the table, how big/electronically structured it is) -- every {property}_{role-or-
# aggregation} descriptor column is built from exactly one of these
# (compute_row_descriptors()), so matching a column's LEADING property name
# (classify_feature_category(), below) classifies the whole column. The physical-property
# side is exactly build_final_csv.py's own --exclude-properties "bulk/thermodynamic
# properties" example group (melting_point through polarizability), verbatim, not invented
# here. atomic_weight and the five electronegativity scales are grouped with periodic table/
# size -- both track periodic-table position/electronic structure rather than being bulk
# material properties. If you'd rather see any of these on the other side, it's a one-line
# edit -- nothing else depends on where the line is drawn.
PHYSICAL_PROPERTIES = {
    "melting_point", "boiling_point", "density", "first_ionization_energy",
    "electrical_conductivity", "specific_heat", "heat_of_fusion", "heat_of_vaporization",
    "thermal_conductivity", "heat_of_atomization", "polarizability",
}
PERIODIC_TABLE_SIZE_PROPERTIES = {
    "atomic_number", "atomic_weight", "atomic_radius", "covalent_radius", "metallic_radius",
    "single_bond_radius", "zunger_radii_sum", "ionic_radius", "crystal_radius",
    "en_pauling", "en_martynov_batsanov", "en_gordy", "en_mulliken", "en_allred_rochow",
    "period_number", "group_number", "family_number", "l_quantum_number",
    "n_valence_electrons", "n_outer_shell_electrons", "metallic_valence",
    "mendeleev_number",
}
CATEGORY_COLOR_MAP = {
    "Physical Property": PHYSICAL_PROPERTY_COLOR,
    "Periodic Table / Size": PERIODIC_SIZE_COLOR,
}
# Fails loudly rather than silently mis-colouring if compute_matrix.PROP_ORDER ever gains/
# loses a property and this split isn't updated to match -- the two sets above must always
# partition PROP_ORDER exactly.
_prop_drift = (set(PROP_ORDER) - PHYSICAL_PROPERTIES - PERIODIC_TABLE_SIZE_PROPERTIES) | \
              ((PHYSICAL_PROPERTIES | PERIODIC_TABLE_SIZE_PROPERTIES) - set(PROP_ORDER))
if _prop_drift:
    raise RuntimeError(
        "plot_correlation_map.py's PHYSICAL_PROPERTIES/PERIODIC_TABLE_SIZE_PROPERTIES split "
        f"is out of sync with compute_matrix.PROP_ORDER -- unmatched propert{'y' if len(_prop_drift) == 1 else 'ies'}: "
        f"{sorted(_prop_drift)}. Update the split (or PROP_ORDER) so they match exactly.")


def classify_feature_category(feature_name):
    """Maps a descriptor column (e.g. "heat_of_atomization_avg_all", "atomic_radius_AB_diff")
    to "Physical Property", "Periodic Table / Size", or None (doesn't match any known base
    property -- e.g. a non-elemental-property column) by matching its leading base-property
    name against PROP_ORDER. Sorted longest-name-first so a property that happened to be a
    prefix of another's name couldn't steal a shorter match (none currently are, but this
    stays correct if PROP_ORDER ever changes)."""
    for prop in sorted(PROP_ORDER, key=len, reverse=True):
        if feature_name == prop or feature_name.startswith(prop + "_"):
            if prop in PHYSICAL_PROPERTIES:
                return "Physical Property"
            if prop in PERIODIC_TABLE_SIZE_PROPERTIES:
                return "Periodic Table / Size"
            return None
    return None


def compute_category_colors(features):
    """{feature: hex colour} for every feature in `features`, via
    classify_feature_category() -- anything unmatched gets UNCLASSIFIED_CATEGORY_COLOR
    (muted grey) rather than being left out, so every column in the strip is always
    coloured."""
    return {f: CATEGORY_COLOR_MAP.get(classify_feature_category(f), UNCLASSIFIED_CATEGORY_COLOR)
            for f in features}


def category_legend_handles(features):
    """Legend swatches for compute_category_colors() -- only for categories actually
    present among `features`, so a run with no unclassified columns doesn't show a stray
    'Unclassified' entry."""
    present = {classify_feature_category(f) or "Unclassified" for f in features}
    order = [("Physical Property", PHYSICAL_PROPERTY_COLOR),
             ("Periodic Table / Size", PERIODIC_SIZE_COLOR),
             ("Unclassified", UNCLASSIFIED_CATEGORY_COLOR)]
    return [Patch(facecolor=color, edgecolor="none", label=label)
            for label, color in order if label in present]


def format_feature_label(name):
    """Display-only formatting: "atomic_weight_A" -> "Atomic Weight A". Only the first
    character of each underscore-separated piece is upper-cased -- the rest of that piece
    is left exactly as it was -- so an embedded abbreviation like "XD" in
    "atomic_weight_XD_sum" stays "XD" (-> "Atomic Weight XD Sum") rather than being
    lowercased to "Xd" the way str.title()/str.capitalize() would. Never used for anything
    other than the text drawn on the figure -- matching against --selected-csv always uses
    the real, untouched column name."""
    return " ".join(w[0].upper() + w[1:] if w else w for w in name.split("_"))


def build_linkage(corr, linkage_method):
    """Same distance/linkage construction as boruta_confirmed_selection.py's
    _cluster_confirmed(), so the tree/ordering drawn here is identical to the one
    select_features.py actually cut from this same correlation matrix (or, with
    --selected-only, the same construction applied fresh to just the selected subset's own
    correlation submatrix)."""
    dist = 1 - corr.abs().clip(upper=1.0).values
    np.clip(dist, 0, None, out=dist)
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    condensed = squareform(dist, checks=False)
    return linkage(condensed, method=linkage_method)


def leaf_order(corr, Z):
    """The same leaf ordering the dendrogram would draw, without actually plotting one --
    used by --heatmap-only so its rows/columns still group correlated features together
    even though the tree itself isn't drawn."""
    return dendrogram(Z, labels=corr.columns.tolist(), no_plot=True)["ivl"]


def _cluster_medoid_highlight(corr, cluster_ids):
    """Shared by both --cutoff-r and --cutoff-n-features: from each cluster in
    `cluster_ids`, keep exactly ONE representative -- the medoid (highest mean
    |correlation| to that cluster's OTHER members), the identical rule
    select_by_dendrogram() uses to pick a real feature set. A singleton cluster's one
    member is trivially its own representative. Returns the resulting set of "final"
    features -- the ones that would actually survive if you selected at this cutoff --
    everything else (a cluster's other, non-representative members: redundant duplicates
    that would be dropped) is left out."""
    features = corr.columns.tolist()
    highlight = set()
    for cid in set(cluster_ids):
        members = [f for f, c in zip(features, cluster_ids) if c == cid]
        if len(members) == 1:
            highlight.add(members[0])
        else:
            sub = corr.loc[members, members].abs()
            avg_corr = (sub.sum(axis=1) - 1) / (len(members) - 1)  # exclude self-correlation
            highlight.add(avg_corr.idxmax())
    return highlight


def _cutoff_distance_for_cluster_count(Z, n_leaves, n_clusters):
    """Only used by --cutoff-n-features, to pick where to draw the vertical cutoff line:
    Z's rows are merges sorted ascending by distance, so after the first (n_leaves -
    n_clusters) of them, exactly n_clusters flat clusters remain -- any distance strictly
    between that last performed merge's height and the next (not performed) merge's height
    would cut the tree at the same partition fcluster's own maxclust already returned; the
    midpoint of that gap is just a readable place to draw the line, not a recomputation of
    the partition itself."""
    m = n_leaves - n_clusters  # merges performed to reach n_clusters
    if m <= 0:
        return 0.0
    if m >= len(Z):
        return float(Z[-1, 2])
    return float((Z[m - 1, 2] + Z[m, 2]) / 2)


def compute_highlight(corr, Z, cutoff_r, cutoff_n_features, selected):
    """Decides which features get bolded/coloured blue, and returns (highlight_set,
    cutoff_distance). With neither --cutoff-r nor --cutoff-n-features: highlight_set is
    just `selected` (the --selected-csv set, exactly the original behaviour),
    cutoff_distance is None (nothing drawn on dendrogram views).

    With --cutoff-r: cuts the SAME linkage Z at that |Pearson r| distance (scipy fcluster,
    criterion="distance", exactly matching boruta_confirmed_selection.py's own r_cutoff
    cutoff_mode). With --cutoff-n-features: cuts Z to exactly that many flat clusters
    instead (scipy fcluster, criterion="maxclust", exactly matching
    boruta_confirmed_selection.py's own n_features cutoff_mode -- fcluster can return
    fewer than requested if the tree doesn't split that finely at any single cut height,
    same caveat as a real select_features.py run). Either way, each resulting cluster then
    keeps exactly one medoid representative (see _cluster_medoid_highlight) -- labels split
    cleanly into bold/blue (kept) vs. plain black (would be dropped). cutoff_distance is
    returned too so dendrogram views can draw the cutoff line at the same value used here
    (1 - cutoff_r directly for --cutoff-r; derived from Z's own merge heights for
    --cutoff-n-features, see _cutoff_distance_for_cluster_count)."""
    if cutoff_r is None and cutoff_n_features is None:
        return selected, None
    n_leaves = len(corr)
    if cutoff_r is not None:
        cutoff_distance = 1 - cutoff_r
        cluster_ids = fcluster(Z, t=cutoff_distance, criterion="distance")
    else:
        k = min(cutoff_n_features, n_leaves)
        cluster_ids = fcluster(Z, t=k, criterion="maxclust")
        n_found = len(set(cluster_ids))
        cutoff_distance = _cutoff_distance_for_cluster_count(Z, n_leaves, n_found)
    return _cluster_medoid_highlight(corr, cluster_ids), cutoff_distance


def compute_leaf_colors(corr, Z, cutoff_distance):
    """Only meaningful when cutoff_distance is not None (--cutoff-r/--cutoff-n-features
    given): returns {feature: hex colour}, one entry per feature in `corr`, matching
    exactly the colour scipy's own dendrogram would draw that feature's below-threshold
    cluster branch in -- a distinct hue per cluster (cycling through CATEGORICAL_PALETTE),
    muted grey for anything that never merges below the threshold. This is what lets a
    cluster's kept representative label be coloured to match its own cluster's branch,
    instead of a single flat colour, so you can see at a glance which cluster each 'final'
    feature came from. Computed via a no_plot dendrogram call so heatmap-only/combined can
    reuse the exact same colour assignment scipy would give the actual tree, without
    drawing one. Returns None when cutoff_distance is None (nothing to colour by)."""
    if cutoff_distance is None:
        return None
    set_link_color_palette(CATEGORICAL_PALETTE)
    try:
        ddata = dendrogram(Z, labels=corr.columns.tolist(), color_threshold=cutoff_distance,
                            above_threshold_color=MUTED_INK, no_plot=True)
    finally:
        set_link_color_palette(None)  # don't leak this override into any other plot
    return dict(zip(ddata["ivl"], ddata["leaves_color_list"]))


def apply_label_style(text_objs, is_sel_flags, colors=None):
    """Highlighted -> bold, coloured either by `colors` (per-leaf, from
    compute_leaf_colors -- matches that leaf's own dendrogram cluster) if given, or plain
    SELECTED_COLOR blue otherwise (the --selected-csv-only case, with no cutoff and so no
    per-cluster colour to match). Everything else is left at its default styling (plain,
    black) -- no per-label change needed for the non-highlighted case."""
    for i, (txt, is_sel) in enumerate(zip(text_objs, is_sel_flags)):
        if is_sel:
            txt.set_fontweight("bold")
            txt.set_color(colors[i] if colors is not None else SELECTED_COLOR)


def make_cmap():
    return LinearSegmentedColormap.from_list(
        "diverging_blue_red", [DIVERGING_BLUE, DIVERGING_MID, DIVERGING_RED])


def plot_dendrogram_only(corr, Z, highlight, cutoff_distance, leaf_colors, args, output):
    """The tree alone, no heatmap -- one row per feature (orientation="left": leaves along
    the y-axis, tree extending rightward), which scales far more readably to hundreds of
    features than trying to cram that many columns under a heatmap. Uses the SAME linkage
    matrix Z the combined heatmap+dendrogram view does, so the two are always the same
    tree, just presented differently.

    With cutoff_distance set (--cutoff-r/--cutoff-n-features), each below-threshold cluster
    gets its OWN colour (cycling through CATEGORICAL_PALETTE via scipy's link-colour
    palette) rather than one flat colour, everything at or above the threshold stays the
    usual muted grey, and a red dotted vertical line marks the cutoff itself. Each cluster's
    kept representative label is bolded and coloured to match its own cluster's branch
    (via leaf_colors, see compute_leaf_colors), so you can see at a glance which cluster
    each 'final' feature came from."""
    n = len(corr)
    fig_height = max(6, n * 0.16 + 1.5)
    fig, ax = plt.subplots(figsize=(9, fig_height))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    if cutoff_distance is not None:
        set_link_color_palette(CATEGORICAL_PALETTE)
        ddata = dendrogram(
            Z, labels=corr.columns.tolist(), orientation="left",
            color_threshold=cutoff_distance, above_threshold_color=MUTED_INK,
            ax=ax, no_labels=False,
        )
        set_link_color_palette(None)  # don't leak this override into any other plot
        ax.axvline(cutoff_distance, color=DIVERGING_RED, linestyle=":", linewidth=1.8,
                   zorder=5)
    else:
        ddata = dendrogram(
            Z, labels=corr.columns.tolist(), orientation="left",
            color_threshold=0, above_threshold_color=MUTED_INK, ax=ax, no_labels=False,
        )
    leaves = ddata["ivl"]  # top-to-bottom leaf order for orientation="left"

    # Same persists-through-redraw approach used everywhere here: decide final label
    # strings up front, set them via set_yticklabels (not by mutating existing Text
    # objects in place), then style the Text objects THAT call returns.
    is_sel = [f in highlight for f in leaves]
    colors = [leaf_colors[f] for f in leaves] if leaf_colors else None
    display = [format_feature_label(f) for f in leaves]
    fontsize = max(5, min(10, 400 / max(n, 1)))
    new_yticks = ax.set_yticklabels(display, fontsize=fontsize)
    apply_label_style(new_yticks, is_sel, colors)

    ax.set_xlabel("Distance (1 − |Pearson r|)", color=MUTED_INK, fontsize=11)
    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=9)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED_INK)
    ax.grid(axis="x", color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    title = args.title or f"Feature correlation clustering ({n} features, {args.linkage} linkage)"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)

    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"\nSaved {output}")


def plot_heatmap_only(corr, Z, highlight, cutoff_distance, leaf_colors, args, output):
    """The heatmap alone, no dendrogram panels -- rows/columns are still reordered by the
    SAME clustering the combined view uses (via leaf_order()), so correlated features still
    group into visible blocks, the tree itself just isn't drawn alongside it. No cutoff line
    here (there's no distance axis to draw it on) -- but the same highlight set (--cutoff-r/
    -n-features or --selected-csv, see compute_highlight()) still drives which labels are
    bold, and the same per-cluster leaf_colors (see compute_leaf_colors) still drives what
    colour, so a representative's label colour still matches its cluster even without a
    tree drawn here to show it directly.

    Unless --hide-property-category, also draws a thin feature-category colour strip along
    the top and right edges of the heatmap (x-tick labels sit at the bottom, y-tick labels
    on the left by default, so both edges are free) -- physical property vs periodic table/
    size, see compute_category_colors(). A SEPARATE channel from the cluster label/branch
    colours above -- it's a strip, not text colour -- so the two never collide even when
    both are shown on the same figure."""
    n = len(corr)
    order = leaf_order(corr, Z)
    corr_ordered = corr.loc[order, order]

    figsize = (max(9, n * 0.11 + 2), max(8, n * 0.11 + 1.5))
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CHART_SURFACE)

    sns.heatmap(
        corr_ordered, cmap=make_cmap(), vmin=-1, vmax=1, center=0, square=True,
        xticklabels=True, yticklabels=True, cbar_kws={"label": "Pearson r"},
        linewidths=0, ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")

    if not args.hide_property_category:
        cat_colors = compute_category_colors(order)
        row_strip = np.array([[to_rgb(cat_colors[f])] for f in order])       # n x 1 x 3
        col_strip = np.array([[to_rgb(cat_colors[f]) for f in order]])       # 1 x n x 3
        divider = make_axes_locatable(ax)
        top_ax = divider.append_axes("top", size="2.5%", pad=0.04)
        top_ax.imshow(col_strip, aspect="auto")
        right_ax = divider.append_axes("right", size="2.5%", pad=0.28)
        right_ax.imshow(row_strip, aspect="auto")
        for strip_ax in (top_ax, right_ax):
            strip_ax.set_xticks([])
            strip_ax.set_yticks([])
            for spine in strip_ax.spines.values():
                spine.set_visible(False)
        top_ax.legend(
            handles=category_legend_handles(order), title="Feature category",
            loc="lower center", bbox_to_anchor=(0.5, 1.0), bbox_transform=top_ax.transAxes,
            borderaxespad=1.2, ncol=3, frameon=False, fontsize=9, title_fontsize=10,
            labelcolor=MUTED_INK,
        )

    is_sel = [f in highlight for f in order]
    colors = [leaf_colors[f] for f in order] if leaf_colors else None
    display = [format_feature_label(f) for f in order]
    fontsize = max(4, min(9, 500 / max(n, 1)))
    new_xticks = ax.set_xticklabels(display, rotation=90, fontsize=fontsize)
    new_yticks = ax.set_yticklabels(display, rotation=0, fontsize=fontsize)
    apply_label_style(new_xticks, is_sel, colors)
    apply_label_style(new_yticks, is_sel, colors)

    # fig.suptitle (not ax.set_title) deliberately -- with the category strip on, `ax` has
    # been shrunk/moved down by the divider to make room for top_ax above it, and a title
    # anchored to ax's own (now lower) top edge would land at or behind top_ax instead of
    # clearing it, however tall top_ax ends up being at this figure's scale. Anchoring to
    # the figure instead keeps the title above everything regardless.
    title = args.title or f"Feature correlation ({n} features, {args.linkage}-linkage order)"
    fig.suptitle(title, y=1.0, fontsize=14, fontweight="bold")

    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"\nSaved {output}")


def plot_combined(corr, Z, highlight, cutoff_distance, leaf_colors, args, output):
    """Heatmap + dendrogram together (the original/default view): dendrogram panels on top
    and left of the grid, heatmap reordered to match. No cutoff line/colouring on the mini
    dendrogram panels here -- seaborn's clustermap doesn't expose the same per-branch colour
    hook plot_dendrogram_only uses -- --cutoff-r/-n-features still drives the label
    highlight and its matching per-cluster colour (leaf_colors), just not the branch
    colours, in this view.

    Unless --hide-property-category, also draws a thin feature-category colour strip
    between the dendrogram panels and the heatmap itself (clustermap's own row_colors/
    col_colors, which it reorders to match the clustering for us) -- physical property vs
    periodic table/size, see compute_category_colors(). A SEPARATE channel from the
    --cutoff-r/-n-features label colours -- a strip, not text colour -- so the two never
    collide even when both are shown together."""
    n = len(corr)
    figsize = (max(10, n * 0.10 + 3), max(10, n * 0.10 + 3))

    cat_colors = compute_category_colors(corr.columns) if not args.hide_property_category else None
    row_colors = pd.Series(cat_colors, name="Category") if cat_colors else None
    col_colors = pd.Series(cat_colors, name="Category") if cat_colors else None

    with sns.axes_style("white"):
        g = sns.clustermap(
            corr, row_linkage=Z, col_linkage=Z, cmap=make_cmap(), vmin=-1, vmax=1, center=0,
            figsize=figsize, xticklabels=True, yticklabels=True,
            cbar_kws={"label": "Pearson r"}, dendrogram_ratio=(0.12, 0.12),
            facecolor=CHART_SURFACE, row_colors=row_colors, col_colors=col_colors,
        )
    g.fig.patch.set_facecolor(CHART_SURFACE)
    if cat_colors:
        g.fig.legend(
            handles=category_legend_handles(corr.columns), title="Feature category",
            loc="upper right", bbox_to_anchor=(1.02, 1.02), frameon=False,
            fontsize=9, title_fontsize=10, labelcolor=MUTED_INK,
        )
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    for ax in (g.ax_row_dendrogram, g.ax_col_dendrogram):
        for line in ax.collections:
            line.set_color(MUTED_INK)

    # IMPORTANT: don't mutate the Text objects get_xticklabels() returns in place -- with
    # xticklabels=True, seaborn/matplotlib can still regenerate tick label text from the
    # underlying formatter on the next draw (e.g. during the tight_layout/bbox_inches="tight"
    # pass in savefig below), silently discarding a bare .set_text("") edit and leaving every
    # label visible regardless. Read the current (real) order first, decide the final label
    # for each position, then set that list through set_xticklabels/set_yticklabels -- the
    # canonical, persists-through-redraw way to change tick text -- and style the Text
    # objects THAT call returns.
    orig_xlabels = [t.get_text() for t in g.ax_heatmap.get_xticklabels()]
    orig_ylabels = [t.get_text() for t in g.ax_heatmap.get_yticklabels()]
    x_is_sel = [f in highlight for f in orig_xlabels]
    y_is_sel = [f in highlight for f in orig_ylabels]
    x_colors = [leaf_colors[f] for f in orig_xlabels] if leaf_colors else None
    y_colors = [leaf_colors[f] for f in orig_ylabels] if leaf_colors else None
    display_x = [format_feature_label(f) for f in orig_xlabels]
    display_y = [format_feature_label(f) for f in orig_ylabels]

    fontsize = max(4, min(9, 500 / max(n, 1)))
    new_xticks = g.ax_heatmap.set_xticklabels(display_x, rotation=90, fontsize=fontsize)
    new_yticks = g.ax_heatmap.set_yticklabels(display_y, rotation=0, fontsize=fontsize)
    apply_label_style(new_xticks, x_is_sel, x_colors)
    apply_label_style(new_yticks, y_is_sel, y_colors)

    title = args.title or f"Feature correlation clustering ({n} features, {args.linkage} linkage)"
    g.fig.suptitle(title, y=1.02, fontsize=14, fontweight="bold")

    g.savefig(output, dpi=200, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"\nSaved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corr-matrix", required=True,
                         help="A correlation-matrix csv written by select_features.py's "
                              "dendrogram/hybrid method (index_col=0, square, features as "
                              "both row and column labels) -- e.g. "
                              "raw_features_avg_correlation_matrix.csv or "
                              "boruta_confirmed_features_avg_correlation_matrix.csv.")
    parser.add_argument("--selected-csv", default=None,
                         help="The top_features_*.csv that run produced (a 'feature' "
                              "column is required). Required for --selected-only. With no "
                              "--cutoff-r, these features are also what gets bolded/coloured "
                              "blue on the figure (everything else stays plain -- not bold, "
                              "black).")
    parser.add_argument("--selected-only", action="store_true",
                         help="Plot ONLY the --selected-csv features instead of the full "
                              "--corr-matrix pool -- e.g. just the ~100 kept representatives "
                              "of a ~500+-feature engineered run, instead of the whole "
                              "correlation matrix. Reclusters fresh from just that subset's "
                              "own pairwise correlations. Requires --selected-csv.")
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--cutoff-r", type=float, default=None,
                         help="A |Pearson r| threshold (e.g. 0.5, this pipeline's own "
                              "historical r_cutoff selection value) -- switches the bolded "
                              "highlight from '--selected-csv membership' to 'the one "
                              "medoid representative this feature's cluster would keep if "
                              "you cut the tree at this distance' (same rule "
                              "select_by_dendrogram() uses for a real feature set): exactly "
                              "one feature per cutoff-cluster is bold and coloured to match "
                              "its own cluster, every other (non-representative, would-be-"
                              "dropped) member of that same cluster stays plain black. Most "
                              "informative once --selected-only means every plotted feature "
                              "IS already selected, so plain selected-csv membership no "
                              "longer distinguishes anything. On dendrogram views, also "
                              "draws a red dotted vertical line at this cutoff and colours "
                              "every below-threshold cluster its own colour (cycling "
                              "through a validated categorical palette). Mutually exclusive "
                              "with --cutoff-n-features -- pick a correlation strength or a "
                              "target count, not both.")
    cutoff.add_argument("--cutoff-n-features", type=int, default=None,
                         help="Say how many final features you want instead of a "
                              "correlation strength -- cuts the tree to exactly this many "
                              "clusters (scipy fcluster, criterion='maxclust', exactly "
                              "matching boruta_confirmed_selection.py's own n_features "
                              "cutoff_mode; can return fewer than requested if the tree "
                              "doesn't split that finely at any single height, same as a "
                              "real select_features.py run). Same medoid-per-cluster "
                              "highlight rule as --cutoff-r otherwise: one bold "
                              "representative per cluster coloured to match its own "
                              "cluster, everything else plain black, plus the same red "
                              "dotted cutoff line and per-cluster coloured branches on "
                              "dendrogram views.")
    parser.add_argument("--linkage", default=LINKAGE_METHOD,
                         help="scipy linkage method (default: %(default)s) -- must match "
                              "whatever select_features.py run produced --corr-matrix, or "
                              "the tree/ordering drawn here won't be the one that run "
                              "actually cut.")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--dendrogram-only", action="store_true",
                       help="Draw just the tree -- no heatmap. Much less dense/easier to "
                            "read at a glance (one row per feature, tree extending to the "
                            "right, same cluster structure), at the cost of not showing "
                            "the underlying pairwise correlation values the heatmap does.")
    view.add_argument("--heatmap-only", action="store_true",
                       help="Draw just the heatmap -- no dendrogram panels. Rows/columns "
                            "are still reordered by the same clustering (correlated "
                            "features still group together visually), the tree just isn't "
                            "drawn alongside it.")
    parser.add_argument("--hide-property-category", action="store_true",
                         help="On --heatmap-only and the combined default view, a thin "
                              "colour strip normally marks each feature as a 'Physical "
                              "Property' (bulk/thermodynamic/electronic -- heat of "
                              "atomization, density, melting point, etc.) or 'Periodic "
                              "Table / Size' (radii, group/period number, valence electron "
                              "counts, etc.), classified from the descriptor's leading "
                              "elemental-property name -- see PHYSICAL_PROPERTIES/ "
                              "PERIODIC_TABLE_SIZE_PROPERTIES at the top of this file. Pass "
                              "this flag to turn the strip (and its legend) off. Has no "
                              "effect on --dendrogram-only, which has no heatmap to put a "
                              "strip on.")
    parser.add_argument("--output", default=None,
                         help="Output image path. Default: derived from --corr-matrix "
                              "(plus a _selectedonly and/or _cutoffR suffix if those flags "
                              "are set), e.g. raw_features_avg_correlation_matrix.csv -> "
                              "raw_features_dendrogram.png (or _dendrogram_only.png / "
                              "_heatmap_only.png with those flags, so none of the views "
                              "overwrite each other if you generate more than one).")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    if args.selected_only and not args.selected_csv:
        raise SystemExit("--selected-only requires --selected-csv -- it restricts the plot "
                          "to exactly those features, so it needs to know which ones.")
    if args.cutoff_r is not None and not (0 <= args.cutoff_r <= 1):
        raise SystemExit(f"--cutoff-r must be between 0 and 1 (it's a |Pearson r| "
                          f"threshold), got {args.cutoff_r}.")
    if args.cutoff_n_features is not None and args.cutoff_n_features < 1:
        raise SystemExit(f"--cutoff-n-features must be at least 1, got "
                          f"{args.cutoff_n_features}.")

    corr = pd.read_csv(args.corr_matrix, index_col=0)
    if corr.shape[0] != corr.shape[1]:
        raise SystemExit(f"{args.corr_matrix} isn't square ({corr.shape[0]} rows x "
                          f"{corr.shape[1]} cols) -- pass the correlation-matrix csv "
                          f"select_features.py wrote, not a feature-list csv.")
    n = len(corr)
    print(f"Loaded {args.corr_matrix}: {n} x {n} correlation matrix")

    selected = set()
    if args.selected_csv:
        sel_df = pd.read_csv(args.selected_csv)
        selected = set(sel_df["feature"])
        missing = selected - set(corr.columns)
        if missing:
            print(f"[warning] {len(missing)} selected feature(s) in {args.selected_csv} "
                  f"aren't in {args.corr_matrix} (e.g. {sorted(missing)[:5]}) -- these "
                  f"can't be plotted/highlighted (make sure --corr-matrix is from the SAME "
                  f"select_features.py run --selected-csv came from).")
            selected -= missing
        print(f"{len(selected)} selected feature(s) loaded from {args.selected_csv}")

    if args.selected_only:
        keep = [f for f in corr.columns if f in selected]
        corr = corr.loc[keep, keep]
        n = len(corr)
        print(f"--selected-only: restricting to just these {n} selected feature(s) and "
              f"reclustering fresh among them (not a pruned view of the full-pool tree).")

    Z = build_linkage(corr, args.linkage)
    highlight, cutoff_distance = compute_highlight(
        corr, Z, args.cutoff_r, args.cutoff_n_features, selected)
    leaf_colors = compute_leaf_colors(corr, Z, cutoff_distance)

    output = args.output
    if not output:
        stem = Path(args.corr_matrix).stem
        base = (stem[: -len("_avg_correlation_matrix")]
                if stem.endswith("_avg_correlation_matrix") else stem)
        if args.selected_only:
            base += "_selectedonly"
        if args.cutoff_r is not None:
            base += f"_cutoff{args.cutoff_r:g}"
        elif args.cutoff_n_features is not None:
            base += f"_cutoffN{args.cutoff_n_features}"
        if args.dendrogram_only:
            output = f"{base}_dendrogram_only.png"
        elif args.heatmap_only:
            output = f"{base}_heatmap_only.png"
        else:
            output = f"{base}_dendrogram.png"

    if args.cutoff_r is not None:
        print(f"Labeling all {n} feature(s) individually ({len(highlight)} would survive "
              f"as a cluster's kept medoid representative if cut at |r| >= "
              f"{args.cutoff_r:g}: bold, coloured to match its own cluster; the other "
              f"{n - len(highlight)} non-representative, would-be-dropped feature(s) stay "
              f"plain black).")
    elif args.cutoff_n_features is not None:
        note = ("" if len(highlight) == args.cutoff_n_features else
                f" (the tree didn't split into exactly {args.cutoff_n_features} clusters "
                f"at any single height, so this is the closest it found -- same caveat as "
                f"a real select_features.py --n-features run)")
        print(f"Labeling all {n} feature(s) individually ({len(highlight)} would survive "
              f"as a cluster's kept medoid representative if cut to "
              f"{args.cutoff_n_features} final feature(s){note}: bold, coloured to match "
              f"its own cluster; the other {n - len(highlight)} non-representative, "
              f"would-be-dropped feature(s) stay plain black).")
    else:
        print(f"Labeling all {n} feature(s) individually "
              f"({len(highlight)} selected representative(s) bold/blue, the rest plain black).")

    if args.dendrogram_only:
        plot_dendrogram_only(corr, Z, highlight, cutoff_distance, leaf_colors, args, output)
    elif args.heatmap_only:
        plot_heatmap_only(corr, Z, highlight, cutoff_distance, leaf_colors, args, output)
    else:
        plot_combined(corr, Z, highlight, cutoff_distance, leaf_colors, args, output)


if __name__ == "__main__":
    main()
