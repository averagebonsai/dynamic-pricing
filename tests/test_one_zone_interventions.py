import numpy as np
import pandas as pd
import pytest

from dynamic_pricing.interventions import (
    OneZoneStudy,
    run_alternating_courthoud_experiment,
    run_calvano_long_experiment,
    run_calvano_stability_experiment,
    run_courthoud_retraining_experiment,
    run_one_zone_intervention,
)


@pytest.mark.parametrize("protocol", ["calvano", "courthoud"])
def test_one_zone_intervention_has_matched_baseline_and_correct_timing(protocol):
    study = OneZoneStudy(seeds=(42, 43), training_turns=20, turns=12, intervention_turn=5)
    trace, benchmarks = run_one_zone_intervention(protocol, study)
    treatment = trace[trace.arm == "intervention"].drop(columns="arm").reset_index(drop=True)
    control = trace[trace.arm == "control"].drop(columns="arm").reset_index(drop=True)
    pd.testing.assert_frame_equal(treatment.query("turn < 5"), control.query("turn < 5"))
    assert set(trace.turn) == set(range(1, 13))
    assert set(trace.loc[trace.arm == "monopoly", "firm"]) == {0}

    if protocol == "calvano":
        forced = treatment[treatment.forced]
        assert set(forced.turn) == {5}
        assert set(forced.firm) == {0}
        assert (forced.q_update == 0).all()
        rivals = treatment.query("turn == 5 and firm == 1").set_index("seed")
        no_shock_rivals = control.query("turn == 5 and firm == 1").set_index("seed")
        pd.testing.assert_series_equal(rivals.multiplier, no_shock_rivals.multiplier)
        for shock in forced.itertuples():
            quotes = benchmarks[2].loc[benchmarks[2].firm_2_multiplier == rivals.loc[shock.seed].previous_multiplier]
            response = quotes.loc[quotes.firm_1_multiplier == shock.multiplier].iloc[0]
            assert response.firm_1_expected_profit == pytest.approx(quotes.firm_1_expected_profit.max())
    else:
        assert not treatment.forced.any()
        deviator = treatment.query("firm == 0 and turn >= 5")
        np.testing.assert_allclose(deviator.epsilon, np.exp(-study.beta * (deviator.turn - 5)))
        for arm in (treatment, control):
            rivals = arm.query("firm == 1 and turn >= 5")
            assert (rivals[["epsilon", "q_update"]] == 0).all().all()


def test_calvano_stability_experiment_branches_at_global_round():
    learning, stability, trace, _ = run_calvano_stability_experiment(
        learning_rounds=100, response_rounds=4, stability_rounds=1,
    )
    assert set(learning.first_round) == {0}
    assert set(learning.last_round) == {99}
    assert (stability.query("firms == 2").stable_rounds >= 1).all()
    assert set(trace.turn) == {100, 101, 102, 103}
    assert set(trace.loc[trace.forced, "turn"]) == {100}
    np.testing.assert_allclose(trace.query("turn == 100").epsilon, np.exp(-2e-5 * 100))


def test_calvano_uses_the_configured_menu_for_learning_and_best_response():
    menu = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4)
    _, _, trace, benchmarks = run_calvano_stability_experiment(
        learning_rounds=100, response_rounds=4, multipliers=menu,
        stability_rounds=10, require_stability=False,
    )
    assert len(benchmarks[2]) == len(menu) ** 2
    assert set(trace.multiplier).issubset(menu)
    assert set(trace.previous_multiplier).issubset(menu)
    prior_rival = trace.query("arm == 'intervention' and firm == 1 and turn == 100").set_index("seed")
    for shock in trace[trace.forced].itertuples():
        rival_price = prior_rival.loc[shock.seed, "previous_multiplier"]
        opponents = benchmarks[2].query("firm_2_multiplier == @rival_price")
        payoff = opponents.loc[opponents.firm_1_multiplier == shock.multiplier, "firm_1_expected_profit"].item()
        assert payoff == pytest.approx(opponents.firm_1_expected_profit.max())


@pytest.mark.parametrize("discount", [0.2, 0.95])
def test_long_calvano_keeps_exact_rounds_around_the_shock_and_discounts_from_it(discount):
    windows, closeup, stability, _ = run_calvano_long_experiment(
        intervention_round=20, total_rounds=24, zoom_rounds=3, discount=discount,
    )
    assert windows.last_round.max() == 23
    baseline = closeup.query("arm == 'baseline'")
    shock = closeup.query("arm == 'intervention'")
    control = closeup.query("arm == 'control'")
    assert set(baseline.turn) == {17, 18, 19}
    assert set(shock.turn) == set(control.turn) == {20, 21, 22, 23}
    assert set(shock.loc[shock.forced, "turn"]) == {20}
    assert set(shock.loc[shock.forced, "firm"]) == {0}
    assert not control.forced.any()
    assert len(stability) == 8
    assert shock.loc[shock.forced, "q_before"].eq(shock.loc[shock.forced, "q_after"]).all()
    posted = pd.concat([baseline, shock]).set_index(["seed", "firm", "turn"]).multiplier
    previous = shock.assign(turn=shock.turn - 1).set_index(["seed", "firm", "turn"]).previous_multiplier
    pd.testing.assert_series_equal(previous, posted.reindex(previous.index), check_names=False)
    nudged_rival = shock.query("firm == 1 and turn == 20")
    assert (nudged_rival.q_after - nudged_rival.q_before).abs().gt(0).any()

    shock_rival = shock.query("firm == 1 and turn == 20").multiplier
    control_rival = control.query("firm == 1 and turn == 20").multiplier
    np.testing.assert_array_equal(shock_rival, control_rival)
    actual = windows.query("arm == 'intervention'").set_index(["seed", "firm"]).discounted_profit
    expected = (shock.expected_profit * discount ** (shock.turn - 20)).groupby([shock.seed, shock.firm]).sum()
    np.testing.assert_allclose(actual.sort_index(), expected.sort_index())


def test_long_courthoud_reset_restarts_only_the_deviators_clock():
    windows, stability, late_start = run_courthoud_retraining_experiment(
        reset_round=100, total_rounds=120, stability_rounds=1,
    )
    assert set(windows.query("arm == 'baseline'").last_round) == {99}
    assert (stability.stable_rounds >= 1).all()
    assert late_start == 118
    first = windows.query("first_round == 100 and arm != 'monopoly'")
    assert (first.query("firm == 1").epsilon == 0).all()
    assert (first.query("firm == 0 and arm == 'intervention'").start_epsilon == 1).all()
    np.testing.assert_allclose(
        first.query("firm == 0 and arm == 'control'").start_epsilon, np.exp(-2e-5 * 100),
    )
    end = windows.query("firm == 0 and arm == 'intervention' and last_round == 119")
    assert len(end) == 8
    np.testing.assert_allclose(end.end_epsilon, np.exp(-2e-5 * 19))


def test_courthoud_retraining_switches_firms_and_retains_the_stability_clock():
    windows, stability = run_alternating_courthoud_experiment(first_reset=20, interval=8, resets=6)
    schedule = stability[["reset_round", "retraining_firm"]].drop_duplicates()
    assert schedule.reset_round.tolist() == [20, 28, 36, 44, 52, 60]
    assert schedule.retraining_firm.tolist() == [0, 1, 0, 1, 0, 1]
    assert windows.last_round.max() == 67
    active = windows.query("phase > 0 and firm == retraining_firm")
    frozen = windows.query("phase > 0 and firm != retraining_firm")
    assert active.start_epsilon.eq(1).all()
    assert frozen[["start_epsilon", "end_epsilon"]].eq(0).all().all()
    np.testing.assert_allclose(active.end_epsilon, np.exp(-2e-5 * 7))
    for _, segments in windows.groupby(["seed", "firm"]):
        np.testing.assert_array_equal(segments.first_round.iloc[1:], segments.last_round.iloc[:-1] + 1)
    for _, streaks in stability.groupby("seed"):
        assert (np.diff(streaks.stable_rounds) <= 8).all()
