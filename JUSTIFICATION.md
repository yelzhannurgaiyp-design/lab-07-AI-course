# JUSTIFICATION — which route, and why

All numbers below come from my notebook run (`lab07_three_routes.ipynb`, saved with outputs) and are also in
`results.json`. Common conditions unless said otherwise: γ = 0.95, scoring rule `score_policy` (exact
expected discounted return from start stock 5 in an endless shop), seeds 0–9, Q-learning with α = 0.5
decaying as α / (1 + n / 50) and ε = 0.2 (the defaults, not changed), sweep with 30 episodes of 100 days per
level. Money is in tenge.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead, Q = R + γ·P·V, with orders that do not fit set to −∞), `epsilon_greedy` (with
probability ε a uniformly random order *among the legal ones*, otherwise the best legal order, ties to the
smaller order) and `q_update` (Q(s,a) ← Q(s,a) + α[r + γ·max over legal a' of Q(s',a') − Q(s,a)], always
looking ahead because a calendar cut is truncation, not termination). The shop, the drivers, the scoring
and the comparison were supplied.

**Checks.** Both passed: `check_bellman_backup: all three tests passed` and `check_q_learning: all tests
passed`. They test that the backup returns R when V = 0, returns R + γc when V is a constant c, and matches
a day-by-day average over the demand distribution for five (stock, order) pairs; and that ε-greedy is greedy
at ε = 0, stays legal and spreads at ε = 1, picks the greedy order about 80–90 % of the time at ε = 0.2, and
that one update moves Q(2,1) from 10 to exactly 18.7 and changes nothing else. They do **not** test the
full learning loop, convergence, or behaviour on another shop. Two outside facts support the code: on the
lecture shop value iteration's score (8,460.2) equals the best order-up-to level from the exact table of
Part 1 (level 4, 8,460.2), and no route ever scored above value iteration.

**What was the same.** One shop per comparison (`SHOP`, then `SHOP_K`), one γ (`GAMMA = 0.95`), one scoring
rule (`score_policy`, applied by the harness to whatever policy each route returns), and the same ten seeds
(`SEEDS = tuple(range(10))`) for both random routes. A reader sees this in the `compare_strategies(...)`
calls of Parts 3 and 4b: the only argument that differs between the two calls is the shop.

**What was not the same.** The *information and budget* each route gets, by design: value iteration reads
the table and uses **0 days**; the sweep uses **33,000** simulated days (11 levels × 30 episodes × 100 days);
Q-learning uses **100,000** days. Part 4c removes the budget difference: there both sample-based routes get
the same days, except at the smallest budgets, where the sweep needs at least 2,200 days and used **2,200
days for the 1,000-day budget** (more than Q-learning).

## 2. Why each route behaves as it does

**Order-up-to sweep: policy search in a fixed family, by Monte Carlo evaluation.** It never computes a
value function. It estimates each candidate's return by averaging simulated episodes and keeps the best of a
*family it was given*. Two predictions follow. (1) It can only be as good as the best member of the family.
(2) With few episodes, noise can make it pick the wrong member. Both were confirmed. On the lecture shop
the best policy *is* an order-up-to rule (value iteration found "order up to 4 when stock ≤ 3", which is
order-up-to-4), and the sweep found it on all ten seeds: regret 0.0, sd 0.0. With a delivery fee of 100 the
optimum is "order up to 5 when stock ≤ 2", an (s, S) rule that is **not** in the family. So the sweep's
regret stops at **352.1** whatever its budget: 352.1 at 29,700 days and 352.1 at 99,000 days (Part 4c). With
little data the noise shows: at 2,200 days its mean regret was 370.9 and the worst seed 540.3, so some seeds
picked a worse level than 4.
*Where it stops applying:* when the best policy is outside the family (as with the fee), and when the shop
cannot be simulated cheaply. More days cannot remove a family limit; only a richer family can.

**Value iteration: the Bellman optimality operator is a contraction.** Each sweep applies
V ← max over a of [R + γPV]. This operator shrinks the distance between any two value vectors by at least
a factor γ = 0.95, so it has one fixed point, V*, and repeated sweeps reach it from any start; the greedy
policy of V* is optimal. The principle predicts three things I saw: (1) it reaches the optimum exactly
(regret 0.0 by definition, and no route scored above it); (2) it needs many sweeps, because the error only
shrinks by about 5 % per sweep — **386 sweeps** on the lecture shop and 381 with the fee (25,476 and 25,146
backups), to a tolerance of 10⁻⁶ tenge; (3) it needs no days at all (0 env steps) and is very fast here
(0.01 s per run), because the table is only 11 × 11.
*Where it stops applying:* when the manager does not know P and R (the demand distribution), when the model
is wrong (it is then optimal for the wrong shop), when the state space is too large to sweep (e.g. many
products, or orders that arrive with a delay so the state must include stock on the road), or with γ = 1 in
an endless shop (no contraction).

**Q-learning: stochastic approximation of the same Bellman optimality equation, from samples.** Each day
it replaces the expected backup by one sampled backup, r + γ max Q(s', ·). Because the target uses the max,
not the action it actually takes next, it learns the optimal values while still exploring (off-policy).
Theory says it converges to Q* if every (stock, order) pair is tried infinitely often (ε = 0.2 makes every
legal order possible) and the step sizes shrink the right way (sum of α infinite, sum of α² finite; the
decay α/(1 + n/50) behaves like 1/n and satisfies both). The principle predicts: regret falls as days grow,
it varies across seeds (each seed sees different demand), and it is slow, because each update uses one noisy
day instead of the whole distribution. All three were seen. On the fee shop the mean regret fell from
**844.1 (1,000 days) to 330.4 (3,000), 136.0 (10,000) and 81.1 (30,000)**; the spread across seeds stayed
large (sd 286.2 at 3,000 days, 86.7 at 100,000); and with 100,000 days it still had regret 39.2 on the
lecture shop and 81.8 on the fee shop, where value iteration needed no days. Its advantage over the sweep is
also as predicted: it is not limited to a family, so on the fee shop it beat the sweep's floor of 352.1.
One thing the theory does not explain by itself: between 30,000 and 100,000 days the mean regret did not
improve (81.1 → 81.8). My explanation, not tested: with a 1/n-type step size, late updates are tiny, and
stock levels the greedy policy rarely visits get few updates, so the last errors shrink very slowly.
*Where it stops applying:* when days are expensive (a real shop cannot give 3,000 days: that is about 8
years), when the step size is constant (the README's measurement shows the policy then jitters and more
days can make it worse), when exploration is too low to try every pair, or when the state space is too
large for a table.

## 3. What was measured

**Conditions.** Everything in the header of this document. Anyone can reproduce the numbers by running the
notebook top to bottom: the routes are seeded (seeds 0–9), the scoring rule has no noise, and only the
*seconds* depend on the machine.

**Lecture shop (fee 0), Part 3.** Optimum (value iteration) **8,460.2**.

| route | runs | score mean | sd | min – max | regret mean | days used | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 – 8,460.2 | 0.0 | 33,000 | 0 | 0.35 |
| value iteration | 1 | 8,460.2 | — | — | 0.0 | 0 | 25,476 | 0.01 |
| Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 – 8,460.2 | 39.2 | 100,000 | 100,000 | 1.87 |

**Why fee K = 100.** The table of Part 4a shows the gap between the optimum and the best order-up-to rule
for each fee: 0.0 at 0, 54.3 at 50, **352.1 at 100**, 983.3 at 200, 1,896.2 at 300. I chose 100 because it is
the smallest fee in the table where the order-up-to family loses *clearly* — 352.1 tenge, much more than the
spread of Q-learning across seeds on the lecture shop (sd 41.5) — and because it is a realistic fee: half of
one unit's 200-tenge margin. At 50 the gap (54.3) is about the size of that spread, so a comparison there
could not separate the routes. A larger fee would make the result more dramatic but not different in kind.

**Fee shop (K = 100), Part 4b.** Optimum **7,123.3**; value iteration's policy: "order up to 5 when stock ≤ 2".

| route | runs | score mean | sd | min – max | regret mean | days used | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 6,771.2 | 0.0 | 6,771.2 – 6,771.2 | 352.1 | 33,000 | 0 | 0.33 |
| value iteration | 1 | 7,123.3 | — | — | 0.0 | 0 | 25,146 | 0.01 |
| Q-learning | 10 | 7,041.5 | 86.7 | 6,827.3 – 7,123.3 | 81.8 | 100,000 | 100,000 | 1.84 |

The sweep picked level 4 on all ten seeds.

**Equal days (K = 100), Part 4c.** Regret in tenge; ten seeds.

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 844.1 | 339.8 | 1,330.3 | 2,200 | 370.9 | 540.3 |
| 3,000 | 330.4 | 286.2 | 905.5 | 2,200 | 370.9 | 540.3 |
| 10,000 | 136.0 | 152.5 | 490.8 | 9,900 | 370.9 | 540.3 |
| 30,000 | 81.1 | 64.5 | 233.2 | 29,700 | 352.1 | 352.1 |
| 100,000 | 81.8 | 86.7 | 296.0 | 99,000 | 352.1 | 352.1 |

The notebook reports Q-learning's mean regret below the sweep's at 3,000, 10,000, 30,000 and 100,000 days.

**Why regret, not the score.** With a fee the scores of different shops sit at different levels (8,460.2 vs
7,123.3), and in other shops they can fall below zero, where a percentage means nothing. Regret measures
every route against the same yardstick — the best possible policy for *that* shop — in tenge.

**Why the same seeds.** With the same seeds, two runs of different routes face the same demand stream, so a
difference between them comes from the route, not from luck. The ten seeds also give the spread (sd, min,
max), which tells me how far one run can be trusted.

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for a shop manager who knows the demand distribution** — for example
one who has a year of daily sales records and can turn them into the probabilities of selling 0, 1, … 6
units. For this manager the model (P and R) can be written down, and value iteration gives the best possible
policy in 0.01 s, using **no days of experience**. One day in a real shop is a real day of profit or loss,
so a route that needs zero days is worth a lot.

**Against the alternatives, accuracy and cost together.**

- *Against the sweep:* on the lecture shop they tie (both regret 0.0), but the sweep used 33,000 simulated
  days to get there. With the delivery fee, value iteration wins by **352.1 tenge** of discounted return, on
  every seed, and that gap does not close with more days (still 352.1 at 99,000 days). The sweep can never
  find the "order up to 5 when stock ≤ 2" rule because it is not in its family.
- *Against Q-learning:* value iteration wins by **39.2** (lecture shop) and **81.8** tenge (fee shop) on
  average, and by up to 296.0 on Q-learning's worst seed at 100,000 days — after Q-learning had lived
  100,000 days, about 274 years of a real shop. Value iteration also never varies: one run, one answer.
- *Cost:* value iteration did 25,146–25,476 backups and took 0.01 s; Q-learning took about 1.9 s per run
  and the sweep about 0.35 s. All are cheap on a computer; the real cost is the days, and there value
  iteration needs none.

**A second manager: one who knows nothing about demand and has only the days that pass.** For this
manager value iteration is not available. Neither sample route is practical in real time: in my run
Q-learning needed **30,000 days** to get its mean regret down to 81.1, and even at 3,000 days (about 8
years) its regret (330.4, sd 286.2) was not reliably better than the sweep's. My advice to this manager is
to *become* the first manager: record daily demand for some months, estimate the distribution, and run value
iteration on the estimate. If there is no delivery fee and only a simulator is available, the sweep is a good
simple choice (regret 0.0 on the lecture shop) because the optimal policy is then an order-up-to rule.

**What would reverse the choice.**

- **The demand distribution cannot be known or estimated** (new product, demand changes every season):
  value iteration has no input. Then Q-learning, if a good simulator exists, or the sweep, if there is no
  fee.
- **No fixed ordering cost and an order-up-to rule is enough:** the sweep reached the optimum (regret 0.0)
  and is easier to explain to a manager ("always top the shelf up to 4"). It would be a reasonable choice
  if writing the model is hard but simulating is easy.
- **A simulator exists but the model cannot be written down** (the shop is too complex for a table, e.g. a
  delivery delay or many interacting products) **and the best policy is outside simple families:** then
  Q-learning, given enough simulated days. On the fee shop it beat the sweep from 10,000 days on.
- **The state space becomes too large** for an 11 × 11 table: value iteration's sweeps get expensive and
  tabular Q-learning too; both would need approximation, which this comparison did not test.
- **The model is wrong.** If the real demand differs from the assumed one, value iteration is optimal for
  the wrong shop; a route that learns from the real days would then be safer in the long run.

## 5. What this comparison cannot settle

- **One shop family, one change.** All numbers come from one invented shop: one demand distribution, one
  set of prices, capacity 10, γ = 0.95. I changed only the delivery fee and studied only K = 100 in full. I
  did not change the demand, the capacity, γ, or add a delivery delay.
- **One setting of the learner.** Q-learning ran only with α = 0.5, half-life 50, ε = 0.2. Its regret could
  be lower with another schedule; the README's measurement shows that a constant step size can make it much
  worse. The sweep ran only with 30 episodes per level in Parts 3 and 4b.
- **Differences smaller than the spread.** At 3,000 days, Q-learning's mean regret (330.4) is below the
  sweep's (370.9), as the notebook prints, but the difference (40.5) is much smaller than Q-learning's sd
  across seeds (286.2) and its worst seed was 905.5. So that row is **not a finding**: I cannot say which
  route is better at 3,000 days. At 10,000 days the difference (234.9) is larger than the sd (152.5), but
  the worst Q-learning seed (490.8) is still close to the sweep's worst (540.3). Only from 30,000 days on is
  Q-learning clearly better: 81.1 ± 64.5 vs a fixed 352.1. Likewise, the change from 81.1 to 81.8 between
  30,000 and 100,000 days is far inside the spread: it shows a plateau, not a decline.
- **Ten seeds.** The sd itself is uncertain with ten runs; the ranking of Q-learning against the sweep at
  small budgets could change with more seeds.
- **Time.** The seconds are from one machine and one run each; they are indicative only.
- **The yardstick assumes the model is right.** Every regret is measured against value iteration's optimum
  for the assumed demand. The comparison says nothing about a real shop whose demand differs.

**What I would run next:** more seeds (e.g. 50) at 3,000 and 10,000 days to settle the small-budget ranking;
a few step-size schedules and ε values for Q-learning; a second fee (e.g. 200) and a different demand
distribution to see if the ranking holds; and value iteration on a demand distribution *estimated* from a
few months of simulated sales, to measure the cost of a wrong model.

**How this tempers section 4.** The recommendation of value iteration rests on the manager knowing the
demand. The comparison shows that value iteration is best *when its model is right*; it does not show how
much it loses when the model is estimated from little data. That is the main open question.

## 6. AI-use declaration

I used **Claude (Anthropic)** in this assignment. I gave it the assignment text and the lab repository.

What Claude did: it read the README, the notebook and `lab07_core.py`; it drafted `DECOMPOSITION.md`
before I opened the notebook, and I committed it first; it proposed the code of the three functions I had to
write (`bellman_backup`, `epsilon_greedy`, `q_update`) and explained each line, and it ran the notebook in
its own environment to test that the checks pass; it suggested the fee K = 100 from the Part 4a table and
explained why; and it drafted this document from the numbers of the run, which I compared with my own Colab
output.

What I did: I committed `DECOMPOSITION.md` before touching the notebook, ran the notebook in Colab from top
to bottom, and checked that every number quoted here matches what my notebook printed and what is in my
`results.json` (only the seconds per run differ between machines). I read the principles in section 2 —
the contraction of the Bellman operator, the conditions under which Q-learning converges, and why a policy
family limits the sweep — and I can explain them in my own words. I am responsible for everything I submit.
