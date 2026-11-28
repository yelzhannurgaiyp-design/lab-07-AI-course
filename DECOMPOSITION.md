# DECOMPOSITION — the task in named parts, before any code

**The task.** Given the shop, obtain an ordering policy by each of three routes (order-up-to sweep, value
iteration, Q-learning), score all three by one rule, see what changes when one condition of the shop
changes, and recommend one route in writing.

Notation used below: `n = capacity + 1 = 11` stock levels (states) and 11 order sizes (actions);
γ is the discount factor; "days" are samples drawn from the shop simulator.

## 1. The subproblems

I split the task into **eight** subproblems. S1 and S2 are shared by everything else; S3–S5 are the three
routes; S6–S8 use the routes to answer the questions; the written recommendation (S9) uses only their
outputs.

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Fix the experimental conditions** | Defines what must be identical for every route: the shop parameters, γ, the start stock, the ten seeds, and later the fee `K`. Nothing else may differ between routes. |
| S2 | **Score a policy (the one rule)** | Turns any policy into one number: its exact expected discounted return from the start stock in an endless shop. Also gives *regret* = optimum − score. |
| S3 | **Route A: order-up-to sweep** | Simulates every level S = 0..10 for some episodes, keeps the level with the best mean simulated return, returns that order-up-to policy. Uses the simulator only. |
| S4 | **Route B: value iteration** | From the transition table `P` and rewards `R`, repeats the Bellman optimality backup until the values settle, returns the greedy policy. Uses the model only, no days. Has two parts: the *backup* (V → Q) and the *driver* (repeat, stop, extract policy). |
| S5 | **Route C: Q-learning** | Lives in the shop day by day, updates one table entry per day, returns the greedy policy of its table. Uses days only, never `P` or `R`. Has three parts: the *choice* (ε-greedy), the *update* (one sampled backup) and the *driver* (days, resets, step size). |
| S6 | **Compare the routes on one shop** | Runs S3, S4, S5 under the conditions of S1, scores each result with S2, repeats the random routes over the same seeds, and reports mean, spread and cost (days, backups, seconds). |
| S7 | **Change one condition** | Chooses a delivery fee `K > 0` where order-up-to rules are visibly worse than the optimum, and repeats S6 on that shop. |
| S8 | **Equal-budget study** | Gives Q-learning and the sweep the same number of days (1,000 to 100,000) on the shop of S7 and records regret against the budget. |
| S9 | **Record and recommend** | Saves all numbers (`results.json`) and argues a choice of route for a named manager, with the conditions that would reverse it. |

**Is the set complete, without overlap?** A reader can check it with two lists. (1) Every *deliverable*
maps to one subproblem: the code cells → S4, S5; the comparison tables → S6, S7, S8; `results.json` and
`JUSTIFICATION.md` → S9; this document is the plan for all of them. (2) Every *question* in the task maps
to one subproblem: "obtain a policy by three routes" → S3–S5, "one scoring rule" → S2, "same conditions" →
S1, "compare" → S6, "change one condition" → S7, "same number of days" → S8, "recommend" → S9. Each
subproblem has exactly one owner of each output (the next section), so nothing is computed twice.

**Could the set be smaller?** S7 and S8 could be merged into "experiments", and S1 could be folded into S6.
I keep them apart on purpose:

- **S1 apart from S6**, because "held identical" is the condition that makes the comparison fair. If the
  seeds or γ live inside the comparison code, a later experiment (S7, S8) can silently change them.
- **S2 apart from the routes**, because a route that scored itself (e.g. Q-learning reporting its own
  average reward) would be judged by a different rule from the others.
- **S7 apart from S8**, because they answer different questions: S7 changes the *shop*, S8 changes the
  *budget*. Mixing them would make it unclear which change moved the result.
- **Backup apart from driver (S4), choice and update apart from driver (S5)**, because the backup and the
  update are the only places where the principle of each route lives; the drivers are bookkeeping.

## 2. Inputs, outputs and data flow

| # | Inputs (name: type, shape) | Outputs (name: type, shape) | When the input is wrong or the result is unusable |
|---|---|---|---|
| S1 | — (chosen once) | `params: ShopParams` (capacity 10, prices in tenge, demand distribution, start stock 5, horizon 100, fee `K`); `gamma: float = 0.95`; `seeds: tuple[int] = (0..9)` | `ShopParams` refuses a shop whose demand does not sum to 1, a negative cost or a start stock off the shelf. γ must be in [0, 1) for the endless-shop score. |
| S2 | `params`, `policy: TablePolicy` (`probs`: float, (11, 11), each row a distribution over legal orders), `gamma` | `score: float` (tenge); `regret = optimum − score: float` | A policy that puts weight on an order that does not fit is refused when it is built. The score solves a linear system, so it needs γ < 1. |
| S3 | `params`, `gamma`, `n_episodes: int`, `seed: int` | `policy` (order-up-to S), `level: int`, `env_steps = 11 × n_episodes × 100: int` | Needs at least 2 episodes per level (for a standard error), so for budgets below 2,200 days it uses more days than asked: the count must be reported, not hidden. If two levels are close, noise can pick the wrong one: that is a result, not an error. |
| S4 | `P: float (11, 11, 11)` with `P[a, s, s']`; `R: float (11, 11)` with `R[s, a]`; `mask: bool (11, 11)` (True where the order fits); `gamma`; tolerance | backup: `Q: float (11, 11)` from `V: float (11,)`; driver: `V*: float (11,)`, greedy `policy`, number of sweeps, `backups = sweeps × legal pairs` | Q on illegal orders is ignored (masked to −∞ before the max). If the values still move after the sweep limit, the driver stops with an error instead of returning a policy. A wrong shape or a non-finite Q on a legal order is an error. |
| S5 | `params` (only to build the simulator and `mask`), `gamma`, `n_steps: int` (days), `seed`, `alpha`, `half_life`, `epsilon` | choice: `action: int` legal for `state`; update: changes `Q[s, a]` in place, returns nothing; driver: `Q: float (11, 11)` (−∞ on illegal orders), greedy `policy`, `env_steps = backups = n_steps` | The choice must never return an order that does not fit (the simulator raises an error if it does). The greedy policy masks illegal orders, so a −∞ entry can never be chosen. When the 100-day episode is cut by the calendar, the update still looks ahead (truncation, not termination). With too few days some pairs are never tried: their Q stays 0 and the policy can be poor — measured in S8, not hidden. |
| S6 | `params`, `gamma`, `seeds`, the three routes, `q_steps`, `sweep_episodes` | `Comparison`: one VI result, one sweep result and one Q-learning result per seed; table rows with score mean, sd, min, max, regret mean, env steps, backups, seconds | Needs at least 2 seeds, otherwise there is no spread. A difference between routes smaller than the spread across seeds is not reported as a finding. |
| S7 | the fee table (optimum and best order-up-to rule for several fees, from S4 and S2), a chosen `K` | `params_K`, a second `Comparison` | `K` must be > 0. If the chosen `K` makes the best order-up-to rule equal to the optimum, the change shows nothing; choose again. |
| S8 | `params_K`, `seeds`, budgets `(1,000 … 100,000)` days | per budget: Q-learning regret mean, sd, max; sweep episodes, days actually used, regret mean, max | When the sweep uses more days than the budget, the row says so, and the comparison at that budget is unequal in the sweep's favour. |
| S9 | all outputs of S6–S8 | `results.json`; `JUSTIFICATION.md` | Every number quoted must exist in the notebook output; a number that does not is removed. |

**Data flow, in order.**

1. S1 fixes `params`, `gamma`, `seeds`.
2. From `params`, the model `P, R` and `mask` are built (input of S4) and the simulator is built (input of
   S3 and S5). S4 never sees the simulator; S3 and S5 never see `P, R`.
3. S4 → `policy_VI`; its score from S2 is the **optimum**. S3 → `policy_sweep` per seed; S5 → `policy_Q`
   per seed.
4. Each policy → S2 → `score`; `optimum − score` → `regret`.
5. S6 collects them into the comparison table for the lecture shop.
6. S4 + S2 over several fees → fee table → choose `K` (S7) → S1 with `K` → steps 2–5 again.
7. S8 reuses S3 and S5 on the shop with `K` at each budget, and the optimum from step 6.
8. S9 reads the tables of S6, S7, S8.

```
S1 ──params, γ, seeds──┬─► model P, R ─► S4 (VI) ──policy──┐
                       └─► simulator ──┬─► S3 (sweep) ─────┼─► S2 (score) ─► S6 (compare) ─► S9
                                       └─► S5 (Q-learning) ┘        ▲            │
                                                                    │   S7 (fee K) ◄─┘
                                                                    └── S8 (equal days)
```

**Can a subproblem be built alone?** Yes, from its row above: each has typed inputs and outputs and a
stated failure behaviour. For example, the backup of S4 can be written and tested with only the shapes of
`P`, `R`, `mask` and `V`: with `V = 0` it must return `R`; with a constant `V = c` it must return `R + γc`
(the rows of `P` sum to one); for any other `V` it must equal the average over the demand distribution of
"reward + γ·V(next stock)". The Q-learning update can be tested on one hand-computed step.

## 3. Constraints, assumptions and the reason for the split

**Constraints.**

| Constraint | Bears on |
|---|---|
| One γ (0.95), one scoring rule (S2), one start stock and the same ten seeds for every route | S1, S2, S6, S7, S8 |
| Value iteration may use `P` and `R` but no days; Q-learning may use days but never `P` or `R`; the sweep may only simulate, and only order-up-to rules | S3, S4, S5 |
| Every returned policy must order only what fits on the shelf (0 … capacity − stock) | S3, S4, S5, S2 |
| Costs are counted the same way: days drawn from the shop, backups, seconds | S6, S8 |
| A day of a real shop costs a real day: 100,000 days is about 274 years | S8, S9 |
| The notebook must run in Colab with numpy only, in about a minute | all |
| This document is written and committed before any code | the whole plan |

**Assumptions, and where each matters.**

1. **The shop is a Markov decision process**: tomorrow's stock depends only on today's stock and order
   (zero lead time, lost sales). Matters for S4 and S5: both rely on the Bellman equation.
2. **Demand is stationary and its distribution is known exactly.** Matters most for S4 (its `P` is built
   from it) and for S2 (the score is exact only for this distribution). If the real demand differs, value
   iteration is optimal for the wrong shop.
3. **The simulator is the shop.** S3 and S5 learn from simulated days; their days are cheap here and not in
   reality.
4. **An endless shop with γ = 0.95 is the right goal**, while episodes last 100 days. Matters for S2 and for
   how S5 handles the calendar cut (truncation, not termination).
5. **Ten seeds are enough to see the spread.** Matters for S6–S8: with only ten, a small difference can be
   noise.
6. **Q-learning's step size and ε are fixed** (α = 0.5 decaying with half-life 50, ε = 0.2). Matters for S5
   and S8: another setting could change Q-learning's results.

**Why this split.** It follows the two things that must not get mixed: *what each route is allowed to
know* (S3 simulator, S4 model, S5 days) and *what must be the same for all* (S1 conditions, S2 score). Each
route is a separate subproblem with a narrow interface — "shop in, policy out" — so the comparison (S6) can
treat them alike and the experiments (S7, S8) reuse them unchanged.

**Alternative split I considered and rejected: one self-contained pipeline per route.** Split the task
into "sweep pipeline", "value-iteration pipeline" and "Q-learning pipeline", each with its own setup,
scoring and report, and merge the three reports at the end. It looks natural, because each route is
taught separately. I rejected it because it duplicates S1 and S2 three times: each pipeline would pick its
own seeds and could score itself in its own way (the sweep by its simulated mean return, Q-learning by its
average reward during learning, value iteration by `V*`). The three numbers would then measure different
things, and the comparison — the point of the task — would not be fair. It also hides the cost: each
pipeline would count "work" in its own unit. Keeping the conditions and the score as shared subproblems
makes "nothing but the route differs" true by construction.

**The single assumption that would hurt most if wrong:** assumption 2, that the demand is stationary and
known. Value iteration's "optimum" — the yardstick for every regret in S6–S8 — is the optimum for the
assumed demand. If the real demand were different or changed over time, the regrets would measure distance
to the wrong target, and the route that needs no model (Q-learning) could be the better choice in practice
even when it loses in this comparison.
