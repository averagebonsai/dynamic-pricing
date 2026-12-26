import numpy as np
import pandas as pd
import pytest

from dynamic_pricing.interventions import (
    OneZoneStudy,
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
