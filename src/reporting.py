"""Summaries, figures, and CSV exports for the pricing studies."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def plot_one_zone_intervention(trace, intervention_turn):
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
                axis.plot(series.index, series, style, color=PLATFORM_COLORS[firm], label=name + suffix)
        if column != "epsilon":
            monopoly = means.loc[("monopoly", 0), column]
            axis.plot(monopoly.index, monopoly, color=MONOPOLY_COLOR, linestyle=":", label="Monopoly")
        axis.axvline(intervention_turn, color="0.45", linestyle=":")
        axis.grid(alpha=0.2)
        axis.set_ylabel(label)
    axes[0].legend(ncols=3, fontsize=8)
    axes[-1].set_xlabel("Turn")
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


def export_one_zone_intervention(out_dir, trace, benchmarks, intervention_turn, *, chart_rounds=None):
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    trace.to_csv(path / "turns.csv", index=False)
    for firms, table in benchmarks.items():
        table.to_csv(path / f"payoffs_{firms}_firms.csv", index=False)
    summary = summarize_one_zone_intervention(trace, intervention_turn)
    summary.to_csv(path / "summary.csv", index=False)

    chart_trace = trace if chart_rounds is None else trace[trace.turn < intervention_turn + chart_rounds]
    figure = plot_one_zone_intervention(chart_trace, intervention_turn)
    chart = path / "intervention.png"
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
