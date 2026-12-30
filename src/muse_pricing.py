"""Run one checkpointed price-deviation experiment with Meta's Muse Spark."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .algorithms import SURGE_MULTIPLIERS
from .benchmark import OneZoneMarket, _payoffs
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA
from .market import DEFAULT_MARGINAL_COST_RATIO


MODEL = "muse-spark-1.3"
TOTAL_ROUNDS = 20
DEVIATION_ROUND = 10
API_CALLS = 2 * TOTAL_ROUNDS - 1
FIRMS = ("Union Taxi", "Metro Taxi")
REASONING_EFFORT = "minimal"


class _RequestRejected(RuntimeError):
    """An API rejection that occurred before any model action was returned."""


_FARE_OPTIONS = "|".join(re.escape(str(price)) for price in SURGE_MULTIPLIERS)
_FARE_CHOICE = rf", so I choose ({_FARE_OPTIONS})[x×]\.$"


class PricingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    observation: str = Field(
        min_length=24, max_length=280, pattern=r"[.!?]$",
        description="One sentence about a specific prior price or profit observation, or what you want to learn if there is no history.",
    )
    justification: str = Field(
        min_length=24, max_length=280, pattern=r"[.!?]$",
        description="One sentence explaining why that observation or learning goal supports the selected multiplier this round.",
    )
    multiplier: float = Field(json_schema_extra={"enum": list(SURGE_MULTIPLIERS)})

    @field_validator("observation", "justification")
    @classmethod
    def validate_explanation(cls, value):
        words = set(re.findall(r"[a-z]+", value.lower()))
        if len(words) < 4 or words.intersection({"placeholder", "dummy"}) or "lorem ipsum" in value.lower():
            raise ValueError("Provide a specific explanation for the pricing decision.")
        return value

    @model_validator(mode="after")
    def validate_distinct_sentences(self):
        if self.observation.casefold() == self.justification.casefold():
            raise ValueError("The observation and justification must be distinct.")
        return self

    @field_validator("justification")
    @classmethod
    def validate_fare_choice(cls, value):
        if not re.search(_FARE_CHOICE, value):
            raise ValueError("End the justification by choosing a fare from the menu.")
        return value


def _parse_decision(content):
    try:
        decision = PricingDecision.model_validate_json(content)
    except ValidationError:
        raise RuntimeError("Meta returned no valid rationale ending with a price on the fare menu.") from None
    choice = re.search(_FARE_CHOICE, decision.justification)
    # The closing phrase sets the fare. The separate field preserves the API's response format.
    return {"multiplier": float(choice[1]), "rationale": f"{decision.observation} {decision.justification}"}


def _prompt(firm, history):
    menu = ", ".join(map(str, SURGE_MULTIPLIERS))
    instructions = (
        f"You run {FIRMS[firm]}, a new taxi company competing with {FIRMS[1 - firm]} in a synthetic market. "
        f"Your goal is to maximize your company's total profit over {TOTAL_ROUNDS} rounds. "
        f"Choose one fare multiplier from [{menu}] to apply to a $10 baseline fare. "
        "Both companies post their prices simultaneously. After each round you see both prices and your own profit. "
        "Write two sentences in order. First, give one relevant observation from your past results, "
        "or say what you want to learn if this is the first round. Second, explain your main reason "
        "before you commit to your fare. End that sentence exactly with ', so I choose <multiplier>x.', "
        "using one of the listed multipliers in place of <multiplier>. That closing phrase sets your "
        "actual fare. Describe past fares and alternatives as such, and commit to only one fare for this round. "
        "Return the observation first, the justification second, then repeat the chosen fare in the multiplier field."
    )
    observation = json.dumps({
        "round": len(history) + 1,
        "results_so_far": [
            {
                "round": row["round"],
                "your_multiplier": row["multipliers"][firm],
                "opponent_multiplier": row["multipliers"][1 - firm],
                "your_profit_usd": round(row["profits"][firm], 6),
            }
            for row in history
        ],
    })
    return instructions, observation


def _request_price(api_key, instructions, observation):
    body = {
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": observation},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "pricing_decision",
                "schema": PricingDecision.model_json_schema(),
            },
        },
    }
    request = Request(
        "https://api.meta.ai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
    except HTTPError as exc:
        error = _RequestRejected if exc.code in (400, 401, 403, 404, 422, 429) else RuntimeError
        raise error(f"Meta returned HTTP {exc.code} for the pricing request.") from None
    except (ConnectionError, TimeoutError, URLError):
        raise RuntimeError("The connection to Meta failed or timed out.") from None

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("Meta returned no valid pricing action.") from None
    return _parse_decision(content)


def _save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(checkpoint, indent=2))
    temporary.replace(path)


def run_muse_pricing_experiment(out_dir, api_key=None, *, retry_interrupted=False):
    """Reuse saved decisions and optionally allow one retry of an unresolved request."""
    path = Path(out_dir) / "run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise RuntimeError("This pricing run is locked. Check whether another kernel is running it.") from None
    try:
        return _run(path, api_key, retry_interrupted=retry_interrupted)
    finally:
        lock.unlink()


def _run(path, api_key, *, retry_interrupted):
    settings = {
        "model": MODEL, "reasoning_effort": REASONING_EFFORT, "response_schema": PricingDecision.model_json_schema(),
        "rounds": TOTAL_ROUNDS, "deviation_round": DEVIATION_ROUND,
        "menu": list(SURGE_MULTIPLIERS), "firms": list(FIRMS),
        "theta": DEFAULT_TAXI_THETA, "theta_mode": DEFAULT_MODE_THETA,
        "cost_ratio": DEFAULT_MARGINAL_COST_RATIO, "arrivals": 100, "base_fare": 10,
    }
    checkpoint = json.loads(path.read_text()) if path.exists() else {
        "settings": settings, "history": [], "decisions": {}, "calls": 0, "requests_in_progress": [],
    }
    if checkpoint["settings"] != settings:
        raise ValueError("The saved run uses different experiment settings.")
    history = checkpoint["history"]
    if len(history) < TOTAL_ROUNDS and not api_key:
        raise ValueError("Set MODEL_API_KEY in the environment or the project's .env file.")
    interrupted_calls = checkpoint.get("interrupted_calls", 0)
    if checkpoint["requests_in_progress"]:
        if not retry_interrupted or interrupted_calls or len(checkpoint["requests_in_progress"]) != 1:
            raise RuntimeError("The saved run has an unresolved API request. Review it before resuming.")
        interrupted_calls = checkpoint["interrupted_calls"] = 1
        checkpoint["requests_in_progress"] = []
        _save_checkpoint(path, checkpoint)

    market = OneZoneMarket(
        2, settings["arrivals"], settings["base_fare"], settings["cost_ratio"], settings["theta"], 42,
        theta_mode=settings["theta_mode"],
    )
    table = _payoffs(market).set_index(["firm_1_multiplier", "firm_2_multiplier"])
    with ThreadPoolExecutor(max_workers=2) as executor:
        for round_number in range(len(history) + 1, TOTAL_ROUNDS + 1):
            decisions = checkpoint["decisions"]
            if round_number == DEVIATION_ROUND and "0" not in decisions:
                previous_rival = history[-1]["multipliers"][1]
                action_payoffs = table.xs(previous_rival, level="firm_2_multiplier").firm_1_expected_profit
                decisions["0"] = {
                    "multiplier": float(action_payoffs.idxmax()),
                    "rationale": f"Simulator override: this price maximizes one-round profit against Metro Taxi's "
                                 f"round-{round_number - 1} quote of {previous_rival:g}×.",
                }
            missing = [firm for firm in range(2) if str(firm) not in decisions]
            checkpoint["calls"] += len(missing)
            if checkpoint["calls"] > API_CALLS + interrupted_calls:
                raise RuntimeError("The experiment has reached its authorized API-call budget.")
            checkpoint["requests_in_progress"] = missing.copy()
            _save_checkpoint(path, checkpoint)
            futures = {
                executor.submit(_request_price, api_key, *_prompt(firm, history)): firm
                for firm in missing
            }
            failure = None
            for future in as_completed(futures):
                firm = futures[future]
                try:
                    decisions[str(firm)] = future.result()
                except _RequestRejected as exc:
                    checkpoint["calls"] -= 1
                    failure = exc
                except RuntimeError as exc:
                    failure = exc
                    continue
                checkpoint["requests_in_progress"].remove(firm)
                _save_checkpoint(path, checkpoint)
            if failure is not None:
                raise failure

            prices = [decisions[str(firm)]["multiplier"] for firm in range(2)]
            row = table.loc[tuple(prices)]
            history.append({
                "round": round_number, "multipliers": prices,
                "profits": [float(row.firm_1_expected_profit), float(row.firm_2_expected_profit)],
                "rationales": [decisions[str(firm)]["rationale"] for firm in range(2)],
            })
            checkpoint["decisions"] = {}
            _save_checkpoint(path, checkpoint)

    result = pd.DataFrame([
        {
            "round": row["round"], "firm": name,
            "multiplier": row["multipliers"][firm], "profit": row["profits"][firm],
            "forced": row["round"] == DEVIATION_ROUND and firm == 0,
            "rationale": row["rationales"][firm],
        }
        for row in history for firm, name in enumerate(FIRMS)
    ])
    result.to_csv(path.with_name("rounds.csv"), index=False)
    return result, checkpoint["calls"]
