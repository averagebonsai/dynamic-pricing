# Modelling choices

The study asks whether independent pricing agents in a simulated NYC ride-hailing market learn to sustain supracompetitive prices. It compares a monopoly with competing platforms using the same pricing algorithm and total fleet size. This document describes the active model. The [public notebook](notebooks/main.ipynb) shows the synthetic Q-learning interventions using the demand and cost assumptions below.

## Data, time, and baseline fares

- The empirical inputs come from January 2026 NYC TLC high-volume for-hire vehicle records. A demand cell is a pickup zone, day of week, and request hour. The prepared data covers 262 pickup zones and 168 hours of the week. The simulation repeats that weekly pattern. Its default episode starts at weekday index 0, hour 0, which corresponds to Sunday midnight under the January 2026 encoding.
- The fare used to construct the route baseline includes the recorded base passenger fare, the black car fund fee, and sales tax. Congestion charges, driver pay, and tips are tracked separately in preprocessing and play no role in the simulated fare or cost.
- Each origin–destination pair gets an average distance and trip time from the full month. Its 1× fare is the observed mean fare for requests made on Tuesdays and Wednesdays from 02:00 up to 04:00, a window treated as low surge. For pairs absent in that window, a linear fare-on-distance fit supplies the baseline. If the simulator has no route entry at all, it uses a five-mile fare calculated from a linear fit to the prepared route table.

See [data preparation](src/data.py) and [route fare lookup](src/market.py).

## Potential riders and historical calibration

- Mean observed demand is the average number of completed trips in each demand cell, including zero-trip hours in the date-by-zone grid.
- Each completed trip's fare is adjusted to its route's baseline distance using a fixed fare intercept. The adjusted fare divided by the route baseline gives the implied historical multiplier. Valid implied multipliers are floored at 1×. Invalid or missing inputs use 1×.
- Historical riders are modelled as facing two ride-hailing quotes at that same implied multiplier. The competing quote is assumed because the records show the completed trip. The model averages the probability of choosing either ride-hailing firm over those records within each cell and divides mean completed trips by that probability to infer the mean number of potential riders. A cell with zero observed trips gets zero latent demand. The same inferred demand table is shared by all market structures.
- Potential arrivals follow a Poisson distribution with that cell-specific mean. The means describe recurring differences across zones and times. The model uses the same price-sensitivity parameters in every cell.

The inversion treats the gap between potential riders and completed trips as a matter of mode choice. Historical shortages or failed matches could also reduce completed-trip counts. The dataset supplies the observed counts and a proxy for offered prices, while the acceptance probabilities come from the assumptions below. See [historical and latent demand](src/demand.py).

## Rider choice and price sensitivity

Each rider chooses between ride-hailing and a subway outside option. Conditional on ride-hailing, they choose a platform. Let $m_i$ be firm $i$'s quoted multiplier and $n$ the number of firms in the zone. The effective multiplier is

$$
m_{\mathrm{eff}}=-\frac{1}{\theta_{\mathrm{firm}}}
\log\left(\frac{1}{n}\sum_{i=1}^{n} e^{-\theta_{\mathrm{firm}}m_i}\right).
$$

The subway's utility is normalized to zero at its assumed fixed $3 fare. The ride-hailing utility intercept gives subway-to-ride-hailing odds of 5 to 1 at a common 1× fare.

$$
P(\mathrm{ride\text{-}hailing})
=\frac{1}{1+5e^{\theta_{\mathrm{mode}}(m_{\mathrm{eff}}-1)}},
\qquad
P(i\mid\mathrm{ride\text{-}hailing})
=\frac{e^{-\theta_{\mathrm{firm}}m_i}}{\sum_{j=1}^{n}e^{-\theta_{\mathrm{firm}}m_j}}.
$$

The unconditional probability of choosing firm $i$ is the product of these probabilities. At equal quotes, the effective multiplier equals the common multiplier, so adding firms leaves the total ride-hailing share unchanged. At a fixed arithmetic mean, a wider spread between two quotes lowers the effective fare and draws more riders to ride-hailing. At zero firm sensitivity, the effective fare is the arithmetic mean and the firms split ride-hailing demand evenly.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `theta` | 4.0 | Sensitivity to differences between firms' quotes. Also affects how strongly cheaper quotes pull down the effective fare. |
| `theta_mode` | 0.6 | Sensitivity of the subway-versus-ride-hailing choice to the effective multiplier. Implies an elasticity of −0.5 at a common 1× price. |
| Baseline subway-to-ride-hailing odds | 5 to 1 | Assumed citywide ratio applied at the common 1× reference fare, giving ride-hailing a 1/6 share. |

The trip ratio pins down the utility gap at one reference price. The two slopes are assumed. Actual trip totals can include journeys where only one mode is practical. The implied elasticity varies with fares even though the sensitivity parameters stay fixed. The $3 fare anchors the subway's utility, with no separate subway-fare elasticity in the model. The default `theta=4` uses Calvano et al.'s price coefficient as a reference for firm switching. See [rider choice](src/demand.py).

## Destinations, fleet, and the hourly transition

- Destinations are sampled from a neural-network classifier trained on completed trips. It uses one-hot encoded pickup zone, weekday, and request hour, with two hidden layers of 128 and 64 units. The default training workflow samples up to 300,000 records and uses a random 15% test split, then a validation split within the remainder. Destination probabilities are shared across firms and depend only on pickup zone and time. Drop-off zones outside the simulated pickup set are mapped to the first pickup zone.
- Each firm has a fixed fleet. The monopoly pools all vehicles, while competitors have separate inventories. Each episode resets the clock and independently distributes each fleet across zones with equal probabilities. Learned weights can carry across episodes.
- All firms post one multiplier per pickup zone in each hourly round. Requests are allocated by the rider-choice model, then served up to each firm's available taxis in that zone. A request that exceeds capacity leaves the model for that step, without queuing or trying another firm. Wait time and available cars do not enter the choice probabilities.
- Matched vehicles are available in their sampled destination in the next hour. Idle taxis are redistributed across zones in proportion to the next hour's latent demand, with a uniform fallback if that demand is zero. Each firm uses the same relocation rule. This gives operators the expected next-hour demand pattern and lets vehicles reposition within a single step. Route travel times are stored but do not determine when vehicles return to service.
- The PettingZoo parallel environment accepts all firms' prices in one step. Per-platform observations are vectors of local inventory bins. The API returns each platform's total profit for the hour and includes the zone-level breakdown used by EXP3. The episode horizon ends the rollout through truncation. [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/)

See [destination prediction](src/destination.py) and [market transitions](src/market.py).

## Prices, costs, and learning

- The action menu is **0.5×, 1.0×, 1.5×, 2.0×, and 2.5×**. A zone's posted multiplier applies to each completed trip's route baseline fare. Trips from the same zone can therefore have different dollar fares even when the multiplier is the same.
- Each completed trip costs **0.5× its baseline fare** by default, independent of the surge multiplier. The cost proxy inherits the route baseline's distance component and fare intercept. With a $10 baseline, the cost is $5, and the margin is $10 multiplied by the difference between the posted multiplier and 0.5. The model charges no idle, repositioning, or other fixed operating costs.
- Each platform runs **EXP3**, with independent action weights for each pickup zone. Monopoly and oligopoly use the same settings. The policy uses the history of local realised rewards through those weights. It does not condition its current price distribution on the hour, current inventory, or rival quotes. Fleets still affect rewards and future availability.
- Weights start equal. Each round samples a price from the weighted distribution with 10% uniform exploration. The zone reward is completed-trip profit divided by $50,000 and clipped to $[0,1]$. EXP3 divides that reward by the sampled action's probability, caps the resulting estimate at 50, and applies a learning rate of 0.1 to the selected log weight. Thus very high profits can share the same reward, and losses have the same reward as zero profit.

See [EXP3](src/algorithms.py) and [episode loop](src/runner.py).

## Synthetic Q-learning interventions

The two experiments use the same one-zone profit table and fare menu as the exact benchmark. Both firms use independent tabular Q-learning. The state is last turn's two prices in duopoly and last turn's own price in monopoly. Each turn pays expected profit from the choice model, without trip sampling or fleet constraints. The public notebook uses eight seeds. Q-tables start from discounted profits against uniformly distributed rival prices. The learning rate is 0.15, the discount factor is 0.95, and the probability of a random action at exploration-clock age $t$ is $e^{-\beta t}$ with $\beta=2\times10^{-5}$ in the public notebook. The standalone notebooks save earlier runs with $\beta=4\times10^{-6}$.

- **Calvano.** The simulation records learning from round 0 to round 499,999. On round 500,000, provided each duopoly policy has stayed stable for 100,000 rounds, the deviator plays the static best response to the rival's previous price and skips its Q-update for that move. The rival learns throughout. Both use their regular policies from round 500,001. The matched control continues without a forced move. Profit differences are discounted over 300 response rounds. [Public notebook](notebooks/main.ipynb)
- **Courthoud.** Both firms learn from round 0 through round 499,999. At round 500,000, after 100,000 rounds of policy stability, the deviator keeps its Q-table and restarts its exploration clock at age zero. The rival plays greedily and keeps its Q-table fixed. In the matched control the rival also freezes, and the deviator keeps its original exploration schedule. Both paths run through round 999,999. The notebook compares expected profits over the final 50,000 rounds. [Public notebook](notebooks/main.ipynb)

## Earlier EXP3 benchmarks and interventions

**One-zone benchmark.** A synthetic zone has 100 expected potential riders per hour, a $10 baseline fare, and enough vehicles to serve all ride-hailing requests. It enumerates expected profits at every allowed price profile. A Nash profile has no profitable unilateral move on the menu. The monopoly optimum maximizes its own profit, and the duopoly joint optimum maximizes the sum of both firms' profits. With current defaults, the monopoly optimum and the duopoly joint optimum are 2.5× on the price menu, while the duopoly Nash price is 1.0× per firm. With continuous prices, the monopoly optimum is about 2.32× and the symmetric duopoly Nash price is about 0.94× per firm. A separate stochastic EXP3 run records how the agent learns. See [benchmark code](src/benchmark.py) and [the one-zone notebook](results/one_zone_benchmark.ipynb).

**NYC monopoly comparison.** Each market trains EXP3, then posts the probability-weighted mean of its learned price distribution in each zone without learning during evaluation. Those fixed prices can fall between grid points. The freeze charts' per-platform reference is the matched monopoly revenue divided by the number of platforms by default. That reference is a learned monopoly outcome. The one-zone Nash benchmark has a different role and supplies no Nash price for the full fleet-constrained NYC simulation.

**NYC freeze and unfreeze.** After baseline training, all firms are evaluated at their fixed expected prices. During the freeze, one designated firm samples prices and learns while the others hold those prices fixed. Then all firms resume learning. In the retain treatment, frozen firms keep their old weights. In the reset treatment, they restart with equal weights. The deviator carries over its learned weights in both treatments. Decision logs show posted prices, action probabilities, requests, completed rides, costs, profit, and weight updates for selected zones. Those traces help distinguish a sampled action or reward update from evidence of strategic responses to deviations.

| Configuration | Fleet | Schedule |
| --- | --- | --- |
| Public full study | 5,000 vehicles across four firms. Equal split of 1,250 each, or 2,000 and three fleets of 1,000. | Seed 42 by default. Each episode covers 120 hours. The freeze protocol uses 100 training, 70 baseline evaluation, and 70 freeze episodes, followed by 70 or 140 post-freeze episodes depending on the scenario. |
| 80,000-taxi freeze study | Two fleets of 40,000. | Seed 42, 120 hours per episode, and 100 training, 70 baseline evaluation, 70 freeze, and 140 post-freeze episodes. Firm 0 is the designated deviator. |

The public full comparison uses 100 training and 70 evaluation episodes on the equal fleet split. The quick profile uses the same model with six-hour episodes, five training episodes, and ten comparison evaluation episodes. Its freeze protocol uses three baseline evaluation, three freeze, and five post-freeze episodes. See [study definitions](src/experiments.py) and the [80,000-taxi notebook](results/courthoud_duopoly_80000_taxis.ipynb).
