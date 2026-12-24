from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl

from dynamic_pricing.algorithms import Exp3Policy
from dynamic_pricing.experiments import Scenario, Study, run_freeze_study, run_market_comparison


def test_comparison_and_freeze_use_the_same_exp3_evaluation(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    latent = pl.DataFrame({
        "PULocationID": [1, 1], "day_of_week": [0, 0], "request_hour": [0, 1],
        "latent_poisson": [50.0, 50.0], "historical_poisson": [30.0, 30.0],
    })
    predictor = SimpleNamespace(
        unique_pu=[1], unique_do=[1], idx_to_do={0: 1},
        encoder=SimpleNamespace(transform=lambda zones: zones),
        model=SimpleNamespace(predict_proba=lambda zones: np.ones((len(zones), 1))),
    )
    inputs = latent, {}, predictor, {1: 1}, {}
    policy = Exp3Policy(gamma=0.15, eta=0.08, reward_normalizer=1_000)
    fleets = (40, 40)
    result = run_market_comparison(
        inputs, tmp_path / "compare", episodes=3, evaluation_episodes=2, steps=2, fleet_size=fleets, policy=policy,
    )
    monkeypatch.setattr("dynamic_pricing.experiments.plot_freeze_revenue", lambda *args, **kwargs: None)
    study = Study(2, 2, 3, 2, 1, (Scenario("equal", fleets, (0,), 1),))
    variants = run_freeze_study(inputs, tmp_path / "freeze", study, policy=policy)

    benchmark = pd.read_csv(tmp_path / "freeze" / "monopoly_benchmark_seed_42.csv")
    assert benchmark["policy"].tolist() == ["exp3", "exp3"]
    assert benchmark["evaluation"].tolist() == ["fixed_expected_prices"] * 2
    assert benchmark["training_episodes"].tolist() == [3, 3]
    assert benchmark["gamma"].tolist() == [policy.gamma] * 2
    assert benchmark["reward_normalizer"].tolist() == [policy.reward_normalizer] * 2
    np.testing.assert_allclose(benchmark["Revenue"], result.monopoly)

    for outcome in variants:
        before = outcome.timeline[outcome.timeline["iteration"] < 2]
        for firm in range(len(fleets)):
            revenue = before.loc[before["firm_id"] == firm, "gross_revenue"]
            np.testing.assert_allclose(revenue, result.revenue[f"platform_{firm + 1}"])
