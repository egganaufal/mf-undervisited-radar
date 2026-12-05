# Undervisited Radar — design notes

## Task

Rank the eligible Roblox games (under 25,000 total visits) in a snapshot by
how likely they are to pass 100,000 visits within the next 30 days. Output at
most 10 ids, likeliest first. The score is a discounted-cumulative-gain style
measure: a correct pick earns `1/log2(rank+1)`, divided by the same sum over
`max(#picks, #breakouts)` ranks — so extra wrong picks dilute the score, and
on a week where nothing breaks out only the empty list scores.

## Approach

A gradient-boosted tree ensemble (300 depth-3 trees, learning rate 0.04,
subsample 0.8) scores each eligible game's breakout probability from 23
hand-built features; the program lists the games at probability ≥ 0.15, at
most 10, highest first. The trees were fitted on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts) and are shipped as fitted
weights in `weights.json`; `main.ts` re-implements the same feature
computation and tree inference in plain TypeScript, with no dependencies and
no randomness, so repeated runs write identical bytes.

### Signals used

- **Recent level and growth.** Median of the last 3 daily visits, and the
  log-linear (exponential) growth slope over all 14 days and over the last 7
  days. Steady growers — daily visits climbing smoothly for two weeks — are
  the core breakout pattern.
- **30-day projections.** The fitted recent level is projected 30 days
  forward under clipped growth with decay (a fast and a slow variant) and
  with no growth at all, each divided by the visits still needed to reach
  100,000. A game only counts if the projection plausibly covers the gap.
- **Staying power.** Favorites share (`favorites/visits`) and average
  session length, plus their product. The spec says these show, noisily,
  whether growth lasts.
- **Spike rejection.** A one-day jump (last day > 5× the median of the
  preceding days) on an established game is treated as a fading spike, not
  growth — the single most common trap in the data. Median-based levels
  (not means) are used throughout so one spike day cannot inflate a level.
- **Fresh launches.** Games with ≤ 3 nonzero days get their own flag; a
  1–3-day-old game at ~1,000 visits/day with decent favorites can break out,
  but its growth rate is unobservable, so the model leans on level and
  quality for these.
- **Week context.** The median growth slope across *all* games in the
  snapshot (the platform's drift) is a feature, and it drives the empty-list
  rule below.

### The empty-list rule

A week where nothing breaks out is "slower and weaker still": the whole
platform drifts down. When the median slope over all games is below −0.013
*and* fewer than 23% of games have a slope above 0.02, the program answers
with the empty list (scores 1 on such a week; any pick scores 0). On the
practice set this rule fires exactly on the three no-breakout weeks and on
no breakout week.

### Adaptive list length

The list is not always 10 long. The 0.15 probability cut keeps quiet weeks
(2–4 breakouts) to a short, high-confidence list — with 2 breakouts and 10
picks the denominator alone caps the score at ~0.36 even with both correct
— while viral weeks (11–18 breakouts) still fill all 10 slots.

## Alternatives considered

- **Pure projection (extrapolate recent level × growth for 30 days, rank by
  projected coverage).** Scored near zero: one-day spikes dominate the top
  of the ranking, and sustained growth is overestimated (growth decays).
- **Logistic regression on the same features.** Leave-one-snapshot-out
  summed score 6.5/12 vs 8.6/12 for the boosted trees; the trees capture
  interactions (e.g. high level only matters with positive slope; new
  launches behave differently) that the linear model misses.
- **Always listing 10.** Costs heavily on quiet weeks and scores 0 on
  no-breakout weeks; the probability cut plus the empty rule fixed both.
- **Using names, creators, ids or dates as signals.** The rules state they
  carry no signal; they are ignored.

## Validation (honest numbers)

Leave-one-snapshot-out evaluation (train on 11 practice snapshots, test on
the held-out one — the fair estimate of hidden-test performance) with the
final configuration:

| case | type | LOSO score |
| ---- | ---- | ---------- |
| p01 | quiet | 0.613 |
| p02 | quiet | 0.613 |
| p03 | quiet | 0.765 |
| p04 | normal | 0.509 |
| p05 | normal | 0.586 |
| p06 | normal | 0.275 |
| p07 | viral | 0.638 |
| p08 | viral | 0.857 |
| p09 | viral | 0.773 |
| p10–p12 | no breakout | 1.000 each |

11 of 12 pass the 0.4 bar; summed score 8.63/12. The known weak spot is
normal weeks like p06 (0.275): several of its breakouts are 1-day-old
launches or games flat at the snapshot that only start rising afterwards,
which no snapshot signal can see.

The shipped model was then re-fitted on all 12 practice snapshots, so its
scores on those same snapshots are 1.000 on every case — that is training-set
memorisation, not expected hidden performance. The LOSO table above is the
number to trust. The brief's own example (`ex1`) is answered with `["g114"]`
as specified.

## House baselines

The rules name the wrong programs that must fail: an empty list every week,
the ten games with the most visits on the last day, and the ten eligible
games with the most total visits. The last-day ranking is exactly the trap
this design avoids (it picks the fading one-day spikes); on the practice set
it scores ~0 on most weeks, while this entry's LOSO scores are above 0.5 on
8 of 9 breakout weeks.

## Runtime notes

- Node 22, standard library only. Runs in ~0.2 s per case (cap is 2 s).
- Reads `/input/<id>.in` (`MAKEFUN_INPUT_DIR` outside a container) and
  writes `/output/<id>.out` (`MAKEFUN_OUTPUT_DIR`); if no input file is
  present it reads the snapshot from stdin and writes the answer to stdout.
- Paths are resolved from the filesystem root; the output directory is never
  deleted, only the single answer file is written. Fully deterministic.
