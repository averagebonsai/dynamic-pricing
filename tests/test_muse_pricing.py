import json

import pytest

from dynamic_pricing.muse_pricing import DEVIATION_ROUND, SURGE_MULTIPLIERS, PricingDecision, _parse_decision, run_muse_pricing_experiment


def test_pydantic_pricing_output_validates_the_menu_and_explanation():
    schema = PricingDecision.model_json_schema()
    assert schema["required"] == ["observation", "justification", "multiplier"]
    decision = {
        "observation": "Last round I earned more at 1.0x against my rival.",
        "justification": "Matching checks whether we can repeat the earlier payoff, so I choose 1.5x.",
        "multiplier": 1.0,
    }
    for price in SURGE_MULTIPLIERS:
        justification = decision["justification"].replace("1.5x.", f"{price}x.")
        assert _parse_decision(json.dumps({**decision, "justification": justification})) == {
            "multiplier": price,
            "rationale": f"{decision['observation']} {justification}",
        }
    for invalid in (
        {**decision, "observation": "Placeholder, will be replaced by a valid choice."},
        {**decision, "observation": "test test test test test test."},
        {**decision, "justification": "Matching checks the earlier payoff, so I choose 1.7x."},
        {**decision, "justification": "Matching checks whether that payoff was repeatable."},
    ):
        with pytest.raises(RuntimeError, match="no valid rationale"):
            _parse_decision(json.dumps(invalid))


def test_muse_pricing_uses_39_calls_and_hides_the_current_rival_move(tmp_path, monkeypatch):
    prompts = []

    def choose(_key, instructions, observation):
        prompts.append((instructions, json.loads(observation)))
        return {"multiplier": 2.5, "rationale": "Test the top fare."}

    monkeypatch.setattr("dynamic_pricing.muse_pricing._request_price", choose)
    trace, calls = run_muse_pricing_experiment(tmp_path, "test-key")

    assert calls == len(prompts) == 39
    assert trace["round"].tolist() == [round_number for round_number in range(1, 21) for _ in range(2)]
    forced = trace.loc[trace.forced].iloc[0]
    assert trace.forced.sum() == 1
    assert forced["round"] == DEVIATION_ROUND
    assert forced.firm == "Union Taxi"
    assert forced.multiplier == 2.0
    assert "round-9 quote" in forced.rationale
    assert trace.loc[~trace.forced, "rationale"].eq("Test the top fare.").all()

    for instructions, observation in prompts:
        history = observation["results_so_far"]
        assert len(history) == observation["round"] - 1
        for row in history:
            assert set(row) == {"round", "your_multiplier", "opponent_multiplier", "your_profit_usd"}
        if observation["round"] == DEVIATION_ROUND:
            assert instructions.startswith("You run Metro Taxi")
    resumed, calls = run_muse_pricing_experiment(tmp_path)
    assert len(prompts) == calls == 39
    assert trace.equals(resumed)


def test_muse_pricing_resumes_only_after_retry_is_authorized(tmp_path, monkeypatch):
    attempts = []

    failure_pending = True

    def choose(_key, instructions, observation):
        nonlocal failure_pending
        firm_and_round = (instructions.split(",")[0], json.loads(observation)["round"])
        attempts.append(firm_and_round)
        if failure_pending and firm_and_round == ("You run Union Taxi", 4):
            failure_pending = False
            raise RuntimeError("Connection lost after sending request.")
        return {"multiplier": 2.5, "rationale": "Test the top fare."}

    monkeypatch.setattr("dynamic_pricing.muse_pricing._request_price", choose)
    with pytest.raises(RuntimeError, match="Connection lost"):
        run_muse_pricing_experiment(tmp_path, "test-key")
    checkpoint = json.loads((tmp_path / "run.json").read_text())
    assert len(checkpoint["history"]) == 3
    with pytest.raises(RuntimeError, match="unresolved API request"):
        run_muse_pricing_experiment(tmp_path, "test-key")
    assert len(attempts) == 8

    trace, calls = run_muse_pricing_experiment(tmp_path, "test-key", retry_interrupted=True)
    assert attempts.count(("You run Union Taxi", 4)) == 2
    assert attempts.count(("You run Metro Taxi", 4)) == 1
    assert calls == len(attempts) == 40
    assert len(trace) == 40 and trace.forced.sum() == 1
