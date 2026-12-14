# Campaign personalisation with contextual Thompson sampling

Can a signal change a campaign's reward without changing which campaign wins?

Across **20,000 synthetic profiles**, removing historical click-through and bounce rates from the reward left the ranking of all 36 choices unchanged for every profile. Changing the model's starting uncertainty, on the other hand, moved the fraction of optimal choices from **16.26% to 90.89%** in this simulation.

This is a reproducible reconstruction of a campaign optimisation experiment. All data is synthetic. No messages are sent.

## The decision

For each user, choose one of three templates, one of three channels (email, SMS or WhatsApp) and one of four local send times (09:00, 12:00, 15:00 or 18:00). The learner sees the user's features and observes one noisy reward for the selected combination. The simulator can score all 36 choices to check how much reward the learner missed.

## Which signals change the ranking?

The simulator awards one point each for matching the preferred channel and sending within an hour of the user's active time. Templates T1, T2 and T3 get fixed bonuses of 0.5, 0 and 0.2 points. Finally, every choice gets the same adjustment for that user.

```text
score(user, action) = channel match + time match + template bonus
                    + 2 × (historical click-through rate − bounce rate)
```

Consider a user who prefers SMS at noon, with a 10% historical click-through rate and a 2% bounce rate.

| Choice | Base score | With history |
| --- | ---: | ---: |
| T1 · SMS · 12:00 | 2.50 | 2.66 |
| T3 · SMS · 12:00 | 2.20 | 2.36 |
| T1 · Email · 12:00 | 1.50 | 1.66 |

Every score rises by 0.16. Subtract any two scores for this user and that adjustment cancels. The [ranking check](experiment.py) compares the full ordering before and after removing the term, including ties.

This conclusion applies to the simulator's expected scores. A learner with limited feedback can still behave differently when its training targets shift. A useful follow-up would be to compare channel-specific click histories, which could change the order.

## How much does the prior matter?

![Average cumulative regret over 4,000 decisions. Random choice ends at 6,756 points, the narrow prior at 2,846 and the wider prior at 418.](results/regret.svg)

**Regret** is the difference between the best available expected score and the score of the chosen action, before observation noise. Zero means the policy picked the best combination.

| Policy | Mean regret per decision ↓ | Mean regret in last 1,000 ↓ | Optimal choices ↑ |
| --- | ---: | ---: | ---: |
| Uniform random | 1.6891 | 1.6805 | 2.68% |
| Thompson sampling, prior SD 0.25 | 0.7116 | 0.6144 | 16.26% |
| Thompson sampling, prior SD 1.00 | 0.1045 | 0.0055 | 90.89% |

Each row averages five runs of 4,000 decisions, using seeds 0–4. Both Thompson policies share the same contexts, noise and underlying random draws in each run. The wider prior gives unfamiliar actions more opportunity to get sampled. Here, that helped the learner discover better combinations early.

[Per-seed results](results/metrics.csv) · [Chart data](results/curves.csv) · [Tests](test_experiment.py)

### Model and limits

- Each action has its own linear model with a zero-mean Gaussian prior. Its coefficients start with a standard deviation of 0.25 or 1.00. Observation noise has standard deviation 0.25 in both cases.
- Scikit-learn encodes channel preference and activity window. The model also receives an intercept and the two historical rates. A rank-one update adjusts only the selected model after each decision.
- The simulator makes preferences observable and gives T1 a built-in advantage. A hand-written rule that matches both preferences and picks T1 would achieve zero regret. This makes the setup useful for checking learning behaviour, but it cannot establish real campaign lift or a universally best prior.

## Reproduce

Tested with Python 3.13. From the repository root on macOS or Linux, run the following commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python plot.py
```

The experiment regenerates both CSVs in `results/`. The plot reads the saved curves and writes `results/regret.svg`. No API keys or external datasets are required.
