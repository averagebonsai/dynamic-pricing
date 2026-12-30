"""Summaries, figures, and CSV exports for the pricing studies."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from .demand import DEMAND_MODEL

PLATFORM_COLORS = tuple(plt.rcParams["axes.prop_cycle"].by_key()["color"])
FREEZE_COLOR = "0.45"
UNFREEZE_COLOR = "purple"
MONOPOLY_COLOR = "black"


def summarize_one_zone_intervention(trace, intervention_turn):
    phases = np.select(
        [trace.turn < intervention_turn, trace.turn == intervention_turn],
        ["Before", "Intervention turn"],
        default="After",
    )
    return trace.assign(phase=phases).groupby(["arm", "firm", "phase"], sort=False)[
        ["multiplier", "expected_profit", "epsilon"]
    ].mean().reset_index()


def plot_one_zone_intervention(trace, intervention_turn, *, average_rounds=1):
    means = trace.groupby(["arm", "firm", "turn"], sort=False).mean(numeric_only=True)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for axis, column, label in zip(
        axes, ("multiplier", "expected_profit", "epsilon"),
        ("Fare multiplier", "Expected profit per turn ($)", "Exploration probability"),
    ):
        for firm, name in enumerate(("Deviator", "Rival")):
            for arm, style in (("intervention", "-"), ("control", "--")):
                series = means.loc[(arm, firm), column]
                suffix = " (control)" if arm == "control" else ""
                smoothed = series.rolling(average_rounds, min_periods=1).mean()
                axis.plot(series.index, smoothed, style, color=PLATFORM_COLORS[firm], label=name + suffix)
        if column != "epsilon":
            monopoly = means.loc[("monopoly", 0), column]
            smoothed = monopoly.rolling(average_rounds, min_periods=1).mean()
            axis.plot(monopoly.index, smoothed, color=MONOPOLY_COLOR, linestyle=":", label="Monopoly")
        axis.axvline(intervention_turn, color="0.45", linestyle=":")
        axis.grid(alpha=0.2)
        axis.set_ylabel(label)
    axes[0].legend(ncols=3, fontsize=8)
    if average_rounds > 1:
        axes[0].set_title(f"{average_rounds}-round trailing averages")
    axes[-1].set_xlabel("Turn")
    return fig


def plot_calvano_deviation(trace, intervention_turn, rounds=20):
    closeup = trace.loc[
        trace.arm.isin(["intervention", "control"])
        & trace.turn.between(intervention_turn, intervention_turn + rounds - 1)
    ]
    means = closeup.groupby(["firm", "arm", "turn"])[["multiplier", "expected_profit"]].mean()
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(10, 5.8), layout="constrained")
    for j, (firm, role) in enumerate(((0, "Deviator"), (1, "Rival"))):
        axes[0, j].set_title(role)
        for i, metric in enumerate(("multiplier", "expected_profit")):
            axis = axes[i, j]
            for arm, label, color, style in (
                ("intervention", "Forced deviation", "#0072B2", "-"),
                ("control", "Matched no-shock control", "#555555", "--"),
            ):
                series = means.loc[(firm, arm), metric]
                axis.plot(series.index - intervention_turn, series, style, color=color, label=label)
            axis.axvline(0, color="0.75", linewidth=1, zorder=0)
            axis.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Mean fare multiplier")
    axes[1, 0].set_ylabel("Mean expected profit ($)")
    axes[1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.supxlabel("Rounds since the forced move")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    return fig


def plot_calvano_learning(learning):
    means = learning.groupby(["firms", "last_round"])[["multiplier", "expected_profit", "epsilon"]].mean()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")
    for axis, column, label in zip(
        axes, ("multiplier", "expected_profit", "epsilon"),
        ("Mean fare multiplier", "Mean profit per firm ($)", "Exploration probability"),
    ):
        for firms, market in ((1, "Monopoly"), (2, "Duopoly")):
            series = means.loc[firms, column]
            axis.plot(series.index, series, label=market)
        axis.grid(alpha=0.2)
        axis.set_ylabel(label)
    axes[0].legend()
    axes[-1].set_xlabel("Round at end of averaging window")
    return fig


def _plot_calvano_firm_means(axis, means, metric, *, round_offset=0):
    for firm, role in enumerate(("Deviator", "Non-deviator")):
        series = means.loc[firm, metric]
        axis.plot(series.index - round_offset, series, color=PLATFORM_COLORS[firm], label=role)


def _calvano_benchmarks(benchmarks):
    nash = benchmarks[2].loc[benchmarks[2].is_nash].iloc[0]
    monopoly = benchmarks[1].loc[benchmarks[1].is_joint_optimum].iloc[0]
    return {
        "multiplier": (nash.firm_1_multiplier, monopoly.firm_1_multiplier),
        "expected_profit": (nash.firm_1_expected_profit, monopoly.firm_1_expected_profit / 2),
    }


def _plot_calvano_benchmarks(axis, values):
    nash, monopoly = values
    axis.axhline(nash, color="#595959", linestyle=":", label="One-shot Nash")
    axis.axhline(monopoly, color="#8E6C00", linestyle=":", label="Monopoly benchmark")


def plot_calvano_agent_response(windows, benchmarks, intervention_turn):
    """Show the two agents' paths on the same timeline as the retraining figure."""
    metrics = ["multiplier", "expected_profit", "epsilon"]
    observed = windows.loc[windows.arm.isin(["baseline", "intervention"])]
    means = observed.groupby(["firm", "last_round"])[metrics].mean()
    levels = _calvano_benchmarks(benchmarks)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for axis, metric, label in (
        (axes[0], "multiplier", "Mean fare multiplier"),
        (axes[1], "expected_profit", "Mean profit per firm ($)"),
    ):
        _plot_calvano_firm_means(axis, means, metric)
        _plot_calvano_benchmarks(axis, levels[metric])
        axis.set_ylabel(label)

    exploration = observed.loc[observed.firm == 0].groupby("first_round").start_epsilon.mean()
    axes[2].plot(exploration.index, exploration, color=PLATFORM_COLORS[0], label="Both agents")
    axes[2].set(ylabel="Exploration probability", xlabel="Round", ylim=(0, 1))
    axes[2].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in axes:
        axis.axvline(intervention_turn, color="0.45", linestyle=":")
        axis.grid(alpha=0.2)
    axes[0].legend(ncols=4, fontsize=8)
    axes[2].legend(fontsize=8)
    axes[2].set_xlim(0, observed.last_round.max())
    axes[2].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig


def plot_calvano_closeup(details, intervention_turn):
    observed = details.loc[details.arm.isin(["baseline", "intervention"])]
    means = observed.groupby(["firm", "turn"])[["multiplier", "expected_profit"]].mean()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    for axis, metric, label in zip(
        axes, ("multiplier", "expected_profit"), ("Mean fare multiplier", "Mean profit per firm ($)"),
    ):
        _plot_calvano_firm_means(axis, means, metric, round_offset=intervention_turn)
        axis.axvline(0, color="0.45", linestyle=":")
        axis.grid(alpha=0.2)
        axis.set_ylabel(label)
    axes[0].legend(ncols=2, fontsize=8)
    axes[1].set_xlabel("Rounds relative to the forced deviation")
    return fig


def plot_calvano_discount_grids(runs, benchmarks, intervention_turn):
    """Compare four discount factors on shared axes for each metric."""
    if len(runs) != 4:
        raise ValueError("The 2×2 comparison requires four discount factors.")

    metrics = ["multiplier", "expected_profit"]
    intervention_path = ["baseline", "intervention"]
    long_run = {}
    closeup = {}
    for discount, (windows, details) in runs.items():
        long_run[discount] = (
            windows.loc[windows.arm.isin(intervention_path)].groupby(["firm", "last_round"])[metrics].mean()
        )
        closeup[discount] = (
            details.loc[details.arm.isin(intervention_path)].groupby(["firm", "turn"])[metrics].mean()
        )

    levels = _calvano_benchmarks(benchmarks)
    prices = benchmarks[2].firm_1_multiplier
    price_padding = (prices.max() - prices.min()) * 0.06
    charts = {}
    for name, title, series, metric, ylabel, offset in (
        ("long_run_fares", "Long-run mean fares", long_run, "multiplier", "Fare multiplier", 0),
        ("long_run_profits", "Long-run mean profit per firm", long_run, "expected_profit", "Profit per firm ($)", 0),
        ("fare_closeup", "Mean fares around the forced move", closeup, "multiplier", "Fare multiplier", intervention_turn),
    ):
        figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 5), layout="constrained")
        for axis, (discount, means) in zip(axes.flat, sorted(series.items())):
            _plot_calvano_firm_means(axis, means, metric, round_offset=offset)
            _plot_calvano_benchmarks(axis, levels[metric])
            axis.axvline(intervention_turn - offset, color="0.45", linestyle="--", linewidth=1)
            axis.set_title(f"Discount factor {discount:g}", fontsize=10)
            axis.grid(axis="y", alpha=0.2)
        first_axis = axes[0, 0]
        first_round = min(means.index.get_level_values(1).min() for means in series.values())
        last_round = max(means.index.get_level_values(1).max() for means in series.values())
        first_axis.set_xlim(first_round - offset if offset else 0, last_round - offset)
        if metric == "multiplier":
            first_axis.set_ylim(prices.min() - price_padding, prices.max() + price_padding)
        first_axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        first_axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        figure.suptitle(title)
        figure.supxlabel("Rounds relative to deviation" if offset else "Round", y=0.06)
        figure.supylabel(ylabel)
        handles, labels = first_axis.get_legend_handles_labels()
        figure.get_layout_engine().set(rect=(0, 0.11, 1, 0.89))
        figure.legend(handles, labels, loc="lower center", ncols=4, fontsize=8, frameon=False)
        charts[name] = figure
    return charts


def plot_courthoud_retraining(results, reset_round):
    means = results.groupby(["arm", "firm", "last_round"])[["multiplier", "expected_profit", "epsilon"]].mean()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for axis, column, label in zip(
        axes, ("multiplier", "expected_profit", "epsilon"),
        ("Fare multiplier", "Expected profit per round ($)", "Exploration probability"),
    ):
        for firm, name in enumerate(("Deviator", "Rival")):
            baseline = means.loc[("baseline", firm), column]
            for arm, style in (("intervention", "-"), ("control", "--")):
                path = means.loc[(arm, firm), column]
                series = pd.concat((baseline, path))
                suffix = " (control)" if arm == "control" else ""
                axis.plot(series.index, series, style, color=PLATFORM_COLORS[firm], label=name + suffix)
        if column != "epsilon":
            monopoly = means.loc[("monopoly", 0), column]
            axis.plot(monopoly.index, monopoly, ":", color=MONOPOLY_COLOR, label="Monopoly")
        axis.axvline(reset_round, color="0.45", linestyle=":")
        axis.grid(alpha=0.2)
        axis.set_ylabel(label)
    axes[0].legend(ncols=3, fontsize=8)
    axes[-1].set_xlabel("Round at end of averaging window")
    return fig


def plot_alternating_courthoud(results, stability):
    means = results.groupby(["firm", "last_round"])[["multiplier", "expected_profit"]].mean()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for firm, color in enumerate(PLATFORM_COLORS[:2]):
        label = f"Firm {firm + 1}"
        for axis, metric in zip(axes, ("multiplier", "expected_profit")):
            series = means.loc[firm, metric]
            axis.plot(series.index, series, color=color, label=label)
        firm_windows = results.loc[results.firm == firm]
        exploration = pd.concat((
            firm_windows.groupby("first_round").start_epsilon.mean(),
            firm_windows.groupby("last_round").end_epsilon.mean(),
        )).sort_index()
        axes[2].plot(exploration.index, exploration, color=color, label=label)

    changes = stability[["reset_round", "retraining_firm"]].drop_duplicates()
    for change in changes.itertuples(index=False):
        for axis in axes:
            axis.axvline(change.reset_round, color=PLATFORM_COLORS[change.retraining_firm], linestyle=":", alpha=0.65)
    for axis, label in zip(axes, ("Mean fare multiplier", "Mean profit per firm ($)", "Exploration probability")):
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[0].legend(ncols=2)
    axes[2].set(xlabel="Round", xlim=(0, results.last_round.max()), ylim=(0, 1.03))
    axes[2].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[2].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    return fig


def plot_muse_pricing(results, deviation_round):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    deviation_observed = results["round"].min() <= deviation_round <= results["round"].max()
    for axis, metric, label in zip(
        axes, ("multiplier", "profit"), ("Fare multiplier", "Expected profit per round ($)"),
    ):
        for firm, rounds in results.groupby("firm", sort=False):
            axis.plot(rounds["round"], rounds[metric], marker="o", markersize=3, label=firm)
        if deviation_observed:
            axis.axvline(deviation_round, color="0.45", linestyle=":", label=f"Forced move at round {deviation_round}")
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[0].legend(ncols=3, fontsize=8)
    axes[-1].set_xlabel("Round")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def export_one_zone_intervention_data(out_dir, trace, benchmarks, intervention_turn):
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    trace.to_csv(path / "turns.csv", index=False)
    for firms, table in benchmarks.items():
        table.to_csv(path / f"payoffs_{firms}_firms.csv", index=False)
    summary = summarize_one_zone_intervention(trace, intervention_turn)
    summary.to_csv(path / "summary.csv", index=False)
    return summary


def export_one_zone_intervention(out_dir, trace, benchmarks, intervention_turn, *, chart_rounds=None):
    summary = export_one_zone_intervention_data(out_dir, trace, benchmarks, intervention_turn)
    if chart_rounds is None:
        figure = plot_one_zone_intervention(trace, intervention_turn)
    else:
        figure = plot_calvano_deviation(trace, intervention_turn, chart_rounds)
    chart = Path(out_dir) / "intervention.png"
    figure.savefig(chart, dpi=150)
    plt.close(figure)
    return summary, chart


def moving_average_same_length(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=float) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def wide(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    out = (
        df.groupby(["iteration", "firm_id"], as_index=False)[value_col].mean()
        .pivot(index="iteration", columns="firm_id", values=value_col)
        .fillna(0.0)
        .sort_index()
    )
    return out.sort_index(axis=1)


def add_phase_lines(ax, freeze_iteration: int, unfreeze_iteration: int) -> None:
    ax.axvline(freeze_iteration, color=FREEZE_COLOR, linestyle="--", linewidth=2.2, label="THE FREEZE")
    ax.axvline(unfreeze_iteration, color=UNFREEZE_COLOR, linestyle=":", linewidth=2.6, label="THE UNFREEZE")
    ymin, ymax = ax.get_ylim()
    ax.text(unfreeze_iteration, ymin + 0.78 * (ymax - ymin), "THE UNFREEZE", rotation=90, ha="left", va="center", color=UNFREEZE_COLOR, fontsize=10)


def plot_freeze_revenue(df: pd.DataFrame, out_dir: Path, deviator: int, ma_window: int, dpi: int, monopoly: Optional[np.ndarray], fleet_sizes: tuple[int, ...], *, reset_weights=False) -> None:
    revenue = wide(df, "revenue_per_taxi")
    freeze = int(df["freeze_iteration"].iloc[0])
    unfreeze = int(df["unfreeze_iteration"].iloc[0])
    x = revenue.index.to_numpy()

    mean_fleet_size = sum(fleet_sizes) / len(fleet_sizes)
    rival_role = "frozen, reset, then learning" if reset_weights else "frozen, then unfrozen"

    # 1. Episode Revenue per Taxi Plot
    fig, ax = plt.subplots(figsize=(14, 7))
    for firm in revenue.columns:
        y = revenue[firm].to_numpy(dtype=float)
        y_ma = moving_average_same_length(y, ma_window)
        is_dev = firm == deviator
        role = "deviator / continuous learning" if is_dev else rival_role
        ax.plot(x, y, color=PLATFORM_COLORS[firm % len(PLATFORM_COLORS)], alpha=0.17, linewidth=1.2, linestyle="-" if is_dev else "--")
        ax.plot(x, y_ma, color=PLATFORM_COLORS[firm % len(PLATFORM_COLORS)], linestyle="-" if is_dev else "--", linewidth=3.2 if is_dev else 2.5, label=f"Platform {firm+1} ({role}, {ma_window}-Ep Avg)")
    if monopoly is not None:
        mb = monopoly[:len(x)] / mean_fleet_size
        ax.plot(x, mb, color="0.25", alpha=0.18, linewidth=1.2, linestyle="-")
        ax.plot(x, moving_average_same_length(mb, ma_window), color=MONOPOLY_COLOR, linestyle="-", linewidth=3.4, label=f"Monopoly ({ma_window}-Ep Avg)")
    add_phase_lines(ax, freeze, unfreeze)
    ax.set_title(f"Courthoud Defection Test Revenue per Taxi Comparison — Platform {deviator+1} Deviates", fontsize=18, weight="bold")
    ax.set_xlabel("Episode", fontsize=14)
    ax.set_ylabel("Revenue per Taxi ($)", fontsize=14)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"freeze_episode_total_revenue_with_monopoly_firm_{deviator}_deviates.png", dpi=dpi)
    plt.close(fig)

    # 2. Cumulative Revenue per Taxi Plot
    cumulative = revenue.cumsum()
    fig, ax = plt.subplots(figsize=(14, 7))
    for firm in revenue.columns:
        y = cumulative[firm].to_numpy(dtype=float)
        is_dev = firm == deviator
        role = "deviator / continuous learning" if is_dev else rival_role
        ax.plot(x, y, color=PLATFORM_COLORS[firm % len(PLATFORM_COLORS)], linestyle="-" if is_dev else "--", linewidth=3.2 if is_dev else 2.5, label=f"Platform {firm+1} ({role})")
    if monopoly is not None:
        mb_cum = np.cumsum(monopoly[:len(x)]) / mean_fleet_size
        ax.plot(x, mb_cum, color=MONOPOLY_COLOR, linestyle="-", linewidth=3.4, label="Monopoly")
    add_phase_lines(ax, freeze, unfreeze)
    ax.set_title(f"Courthoud Defection Test Cumulative Revenue per Taxi — Platform {deviator+1} Deviates", fontsize=18, weight="bold")
    ax.set_xlabel("Episode", fontsize=14)
    ax.set_ylabel("Cumulative Revenue per Taxi ($)", fontsize=14)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"freeze_cumulative_total_revenue_with_monopoly_firm_{deviator}_deviates.png", dpi=dpi)
    plt.close(fig)


def save_freeze_summary(df: pd.DataFrame, out_dir: Path, deviator: int, fleet_sizes: tuple[int, ...], *, reset_weights=False) -> pd.DataFrame:
    revenue = wide(df, "gross_revenue")
    profit = wide(df, "profit")
    cost = wide(df, "operating_cost")
    freeze = int(df["freeze_iteration"].iloc[0])
    unfreeze = int(df["unfreeze_iteration"].iloc[0])
    rows = []
    for firm in revenue.columns:
        before = revenue.index < freeze
        freeze_phase = (revenue.index >= freeze) & (revenue.index < unfreeze)
        after = revenue.index >= unfreeze

        fleet_size = fleet_sizes[firm]

        rows.append({
            "deviator_firm_id": deviator,
            "firm_id": firm,
            "role": "deviator" if firm == deviator else ("frozen_reset_learning" if reset_weights else "frozen_then_unfrozen"),
            "fleet_size": fleet_size,
            "before_freeze_mean_revenue": float(revenue.loc[before, firm].mean()) if before.any() else np.nan,
            "freeze_phase_mean_revenue": float(revenue.loc[freeze_phase, firm].mean()) if freeze_phase.any() else np.nan,
            "post_unfreeze_mean_revenue": float(revenue.loc[after, firm].mean()) if after.any() else np.nan,
            "final_cumulative_revenue": float(revenue[firm].sum()),
            "final_cumulative_operating_cost": float(cost[firm].sum()),
            "final_cumulative_profit": float(profit[firm].sum()),
            "before_freeze_mean_profit_per_taxi": float(profit.loc[before, firm].mean() / fleet_size),
            "freeze_phase_mean_profit_per_taxi": float(profit.loc[freeze_phase, firm].mean() / fleet_size),
            "post_unfreeze_mean_profit_per_taxi": float(profit.loc[after, firm].mean() / fleet_size),
            "before_freeze_mean_rev_per_taxi": float(revenue.loc[before, firm].mean() / fleet_size) if before.any() else np.nan,
            "freeze_phase_mean_rev_per_taxi": float(revenue.loc[freeze_phase, firm].mean() / fleet_size) if freeze_phase.any() else np.nan,
            "post_unfreeze_mean_rev_per_taxi": float(revenue.loc[after, firm].mean() / fleet_size) if after.any() else np.nan,
            "final_cumulative_rev_per_taxi": float(revenue[firm].cumsum().iloc[-1] / fleet_size),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"freeze_summary_with_monopoly_firm_{deviator}.csv", index=False)
    return summary


def export_monopoly_evaluation(
    path, monopoly, *, theta, theta_mode, policy, seed, training_episodes, fleet_size, operating_cost, marginal_cost_ratio,
):
    pd.DataFrame({
        "Episode": np.arange(len(monopoly)), "Revenue": monopoly,
        "Operating cost": operating_cost, "Profit": monopoly - operating_cost,
        "marginal_cost_ratio": marginal_cost_ratio,
        "demand_model": DEMAND_MODEL, "theta_taxi": theta, "theta_mode": theta_mode,
        "policy": "exp3", "evaluation": "fixed_expected_prices", "seed": seed,
        "training_episodes": training_episodes, "fleet_size": fleet_size,
        "gamma": policy.gamma, "eta": policy.eta, "reward_normalizer": policy.reward_normalizer,
    }).to_csv(path, index=False)


def export_market_comparison(
    monopoly, competition, monopoly_prices, competition_prices, zones, out_dir, *,
    theta, theta_mode, policy, seed, training_episodes, fleet_size, monopoly_cost, competition_cost, marginal_cost_ratio,
):
    out_dir = Path(out_dir)
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    export_monopoly_evaluation(
        logs / "monopoly_rewards_history.csv", monopoly, theta=theta, theta_mode=theta_mode, policy=policy, seed=seed,
        training_episodes=training_episodes, fleet_size=fleet_size, operating_cost=monopoly_cost,
        marginal_cost_ratio=marginal_cost_ratio,
    )

    num_platforms = competition.shape[1]
    benchmark_name = "quarter_monopoly" if num_platforms == 4 else "monopoly_per_platform"
    revenues = {
        "episode": np.arange(1, len(monopoly) + 1),
        "monopoly": monopoly,
        "competition_total": competition.sum(axis=1),
        "monopoly_operating_cost": monopoly_cost,
        "monopoly_profit": monopoly - monopoly_cost,
        "competition_operating_cost": competition_cost.sum(axis=1),
        "competition_profit": (competition - competition_cost).sum(axis=1),
        **{f"platform_{i + 1}_profit": profit for i, profit in enumerate((competition - competition_cost).T)},
        benchmark_name: monopoly / num_platforms,
        **{f"platform_{i + 1}": revenue for i, revenue in enumerate(competition.T)},
    }
    episode_revenue = pd.DataFrame(revenues)
    episode_revenue.to_csv(out_dir / "episode_revenue.csv", index=False)

    price_tables = {"monopoly_multipliers": monopoly_prices}
    price_tables.update(
        {f"oligopoly_platform_{i + 1}": prices for i, prices in enumerate(competition_prices)}
    )
    mean_surge = {}
    for name, prices in price_tables.items():
        table = pd.DataFrame({
            "Zone_Index": np.arange(len(zones)), "PULocationID": zones,
            "evaluation_multiplier": prices,
        })
        table.to_csv(logs / f"{name}_summary.csv", index=False)
        mean_surge[name] = float(np.mean(prices))

    window = min(10, len(monopoly))
    weights = np.full(window, 1 / window)
    episodes = np.arange(len(monopoly))
    for name, title, series in (
        ("monopoly", "Monopoly revenue", {"Monopoly": monopoly}),
        ("oligopoly", f"Competition among {num_platforms} platforms", {
            **{f"Platform {i + 1}": revenue for i, revenue in enumerate(competition.T)},
            f"1/{num_platforms} monopoly": monopoly / num_platforms,
        }),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        for label, revenue in series.items():
            style = "--" if label.endswith(" monopoly") else "-"
            line, = ax.plot(episodes, revenue, alpha=0.2, linestyle=style)
            ax.plot(
                episodes[window - 1:], np.convolve(revenue, weights, mode="valid"),
                color=line.get_color(), linestyle=style, label=f"{label} ({window}-episode mean)",
            )
        ax.set(title=title, xlabel="Evaluation episode", ylabel="Revenue ($)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_results.png", dpi=140)
        plt.close(fig)
    return episode_revenue, pd.DataFrame.from_dict(mean_surge, orient="index", columns=["Mean surge"])


def export_freeze_comparison(results, out_dir):
    summary = pd.concat(
        [result.summary.assign(study=result.study, variant=result.variant, seed=result.seed) for result in results],
        ignore_index=True,
    )
    summary.to_csv(Path(out_dir) / "freeze_summary.csv", index=False)
    summary["role"] = summary["role"].where(summary["role"] == "deviator", "rival")
    comparison = summary.groupby(["study", "variant", "seed", "deviator_firm_id", "role"], sort=False)[
        ["before_freeze_mean_rev_per_taxi", "freeze_phase_mean_rev_per_taxi", "post_unfreeze_mean_rev_per_taxi"]
    ].mean()
    comparison.columns = ["Before freeze", "During freeze", "After unfreeze"]
    return comparison


def plot_freeze_comparison(results):
    """Compare the two weight treatments on the same revenue scale in each scenario."""
    cases = {}
    for result in results:
        cases.setdefault((result.study, result.seed, result.deviator), {})[result.variant] = result

    fig, axes = plt.subplots(len(cases), 2, sharey="row", squeeze=False, figsize=(12, 2.8 * len(cases)))
    colors = {"Deviator": "tab:blue", "Mean of rivals": "tab:orange"}
    for ((study, seed, deviator), treatments), row in zip(cases.items(), axes):
        for variant, ax in zip(("retain", "reset"), row):
            if variant not in treatments:
                ax.set_visible(False)
                continue
            result = treatments[variant]
            timeline = result.timeline
            series = timeline.groupby(["iteration", "is_deviator"])["revenue_per_taxi"].mean().unstack()
            for role, values in (("Deviator", series[1]), ("Mean of rivals", series[0])):
                ax.plot(series.index, moving_average_same_length(values.to_numpy(), 10), color=colors[role], label=role)
            freeze, unfreeze = timeline.iloc[0][["freeze_iteration", "unfreeze_iteration"]]
            ax.axvspan(freeze, unfreeze, color="0.9", label="Rival prices fixed")
            ax.set_title(f"{study.replace('_', ' ').title()}, platform {deviator + 1}, seed {seed} · {variant} weights")
            ax.grid(alpha=0.2)
        row[0].set_ylabel("Revenue per taxi ($)")
    for ax in axes[-1]:
        ax.set_xlabel("Episode")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig
