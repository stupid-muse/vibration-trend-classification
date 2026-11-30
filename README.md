**[Vibration trend classification](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)** — a make.fun bounty entry by [stupid-muse](https://github.com/stupid-muse).

# Vibration trend classification

`main.py` classifies an irregularly sampled vibration time series into one
of five labels — `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data` — and, for a genuine change, estimates its
onset time. Pure Python 3 standard library; no network, no randomness, no
wall-clock: the same input always produces byte-identical output.

## Running

The program reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) — each a JSON object with equal-length `timestamps` (elapsed
days) and `values` arrays — and writes the matching `.out` file to
`MAKEFUN_OUTPUT_DIR` (default `/output`): one JSON object with exactly the
keys `label` and `onset_time` (a number for the change labels, `null`
otherwise).

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## How it works

1. **Floor split.** Inactive periods log a tight cluster of low "floor"
   readings, separated from the active readings by a large multiplicative
   gap. The split is chosen by the tightest low cluster across all
   qualifying gaps and accepted only if it looks like inactivity (few
   runs; a low absolute level, or a minority embedded between active
   readings) — so a step's pre-level or a cycle's troughs are never
   mistaken for a floor. Floor-valued readings in runs of two or more are
   inactive; isolated ones are glitches and stay active.
2. **Sufficiency rules.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` regardless of shape. A short,
   abrupt, elevated tail (2–5 readings, departure midpoint less than 7
   days before the last reading, no earlier confirmed change and not a
   return to an earlier high regime) is also `insufficient_data`.
3. **Binning.** Active readings are aggregated into equal-count bins whose
   levels are medians of a local envelope (the 70th percentile of each
   reading's 15 nearest neighbours, in log space). The envelope flattens
   fast cycles and glitches; equal-count bins keep time resolution where
   readings are dense, so even a short spike spans several bins.
4. **Hypotheses**, tested in order: a spike (two L1 splits, middle segment
   high, third back near the first); a continuous flat-then-linear
   "hockey stick" rise; a single change whose post segment either trends
   (a rise) or stays put (a step — rejected if the level keeps returning
   to the pre level, i.e. a recurring operating level); and a two-stage
   rise. A candidate change must satisfy the confirmation guards (enough
   active readings, spanning enough time, on both sides of the onset).
5. **Onset refinement.** Steps and spikes use the first corroborated
   crossing of the geometric midpoint between segment levels on the raw
   readings; rises use the crossing nearest the departure boundary on a
   median envelope. Either way the answer is the midpoint between the
   last at-baseline reading and the first departed one, matching the
   reference convention.
