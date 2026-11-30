"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Pure Python standard library, deterministic.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- utilities

def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wmedian(pairs):
    """Weighted median of (value, weight) pairs."""
    pts = sorted(pairs)
    total = sum(w for _, w in pts)
    acc = 0.0
    for val, w in pts:
        acc += w
        if acc >= 0.5 * total:
            return val
    return pts[-1][0]


# ---------------------------------------------------------------- floor split

def floor_values(values):
    """Return the cut value of the low 'floor' cluster, or None.

    The floor cluster is found as the largest multiplicative gap between
    consecutive sorted values in the lower 90% of the range, when that gap
    is at least 2.5x. The split is accepted only if it also looks like
    inactivity rather than a level change or a cycle: the low readings must
    form few runs, and either sit at a low absolute level (a sensor floor)
    or be a minority embedded between active readings on both sides (so a
    genuine step's pre-level, which starts the series or dominates it, is
    never mistaken for a floor).
    """
    s = sorted(values)
    n = len(s)
    best = None  # (below-cluster spread, -ratio, cut)
    for i in range(n - 1):
        a, b = s[i], s[i + 1]
        if a <= 0 or b / a < 2.5:
            continue
        below = s[:i + 1]
        if len(below) >= 5:
            spread = quantile(below, 0.95) / quantile(below, 0.05)
        else:
            spread = below[-1] / below[0]
        cand = (spread, -b / a, a)
        if best is None or cand < best:
            best = cand
    if best is None:
        return None
    best_cut = best[2]
    low = [v <= best_cut for v in values]
    n_below = sum(low)
    runs = 0
    prev = False
    for b in low:
        if b and not prev:
            runs += 1
        prev = b
    if runs > max(4, n_below // 6):
        return None  # interleaved throughout: cycle troughs, not a floor
    if best_cut <= 0.3:
        return best_cut
    if n_below < n // 2 and not low[0] and not low[-1]:
        return best_cut  # embedded minority blocks: inactive periods
    return None


def active_mask(timestamps, values):
    """Boolean mask of 'active' readings.

    Floor-valued readings are inactive when they occur in a run of two or
    more consecutive floor-valued readings (an inactive period logging its
    floor). An isolated floor-valued reading is a glitch during an active
    period and counts as active.
    """
    cut = floor_values(values)
    n = len(values)
    if cut is None:
        return [True] * n
    low = [v <= cut for v in values]
    mask = []
    for i in range(n):
        if not low[i]:
            mask.append(True)
        else:
            run = (i > 0 and low[i - 1]) or (i + 1 < n and low[i + 1])
            mask.append(not run)
    return mask


# ---------------------------------------------------------------- binning

def envelope(ay, k=15, q=0.7):
    """Local operating envelope: for each reading, a quantile of the
    log-values of its k nearest readings (by index).

    This flattens fast cycles (trough/peak alternation within hours) and
    isolated glitches, so downstream bin levels track the baseline envelope
    instead of aliasing with the cycle phase.
    """
    n = len(ay)
    if n == 0:
        return []
    k = min(k, n)
    half = k // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, lo + k)
        lo = max(0, hi - k)
        out.append(quantile(ay[lo:hi], q))
    return out


def build_bins(at, ay):
    """Aggregate active readings (times, log-values) into equal-count bins.

    Returns (bin_t, bin_level, bin_w): bin median time, robust level
    (median of the readings' local envelope values), and reading count.
    Equal-count bins keep time resolution where readings are dense (a short
    spike still spans several bins) and statistical weight where they are
    sparse.
    """
    env = envelope(ay)
    n = len(at)
    group = max(3, int(round(n / 24.0)))
    bt, bl, bw = [], [], []
    i = 0
    while i < n:
        j = min(i + group, n)
        if n - j < 2 and j < n:  # fold a tiny tail chunk into this bin
            j = n
        bt.append(median(at[i:j]))
        bl.append(median(env[i:j]))
        bw.append(j - i)
        i = j
    return bt, bl, bw


def noise_scale(levels):
    """Robust scale of bin-level noise from successive differences."""
    diffs = [abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1)]
    if not diffs:
        return 0.05
    return max(0.04, 1.4826 * median(diffs) / math.sqrt(2.0))


# ---------------------------------------------------------------- segmentation

def seg_cost(levels, weights, i, j):
    """L1 cost of bins [i, j) around their weighted median."""
    if j <= i:
        return 0.0, 0.0
    med = wmedian([(levels[k], weights[k]) for k in range(i, j)])
    cost = sum(weights[k] * abs(levels[k] - med) for k in range(i, j))
    return cost, med


def best_splits(levels, weights):
    """Best 0-, 1- and 2-change-point L1 segmentations of the bin levels.

    Returns (cost0, (cost1, s1, m_pre, m_post), (cost2, s1, s2, m1, m2, m3)).
    Splits keep at least 2 bins per segment.
    """
    nb = len(levels)
    cost0, _ = seg_cost(levels, weights, 0, nb)
    best1 = None
    for s in range(2, nb - 1):
        c1, m1 = seg_cost(levels, weights, 0, s)
        c2, m2 = seg_cost(levels, weights, s, nb)
        tot = c1 + c2
        if best1 is None or tot < best1[0]:
            best1 = (tot, s, m1, m2)
    best2 = None
    for s1 in range(2, nb - 3):
        c1, m1 = seg_cost(levels, weights, 0, s1)
        for s2 in range(s1 + 2, nb - 1):
            c2, m2 = seg_cost(levels, weights, s1, s2)
            c3, m3 = seg_cost(levels, weights, s2, nb)
            tot = c1 + c2 + c3
            if best2 is None or tot < best2[0]:
                best2 = (tot, s1, s2, m1, m2, m3)
    return cost0, best1, best2


def fit_rise(bt, bl, bw):
    """Best continuous flat-then-linear fit ('hockey stick') over the bins.

    The line starts at the pre-onset level (a rise departs from the baseline,
    it does not jump) and rises with a single slope. Returns
    (cost, onset_bin, pre_level, slope_per_day, total_rise) or None, where
    total_rise is the line's rise from the onset bin to the last bin.
    """
    nb = len(bl)
    best = None
    for s in range(1, nb - 2):
        pre_cost, pre_med = seg_cost(bl, bw, 0, s)
        # slope through the origin on (t - t_s, level - pre_med), weighted LS
        num = 0.0
        den = 0.0
        for k in range(s, nb):
            dt = bt[k] - bt[s]
            num += bw[k] * dt * (bl[k] - pre_med)
            den += bw[k] * dt * dt
        if den <= 0:
            continue
        slope = num / den
        if slope <= 0:
            continue
        cost = pre_cost
        for k in range(s, nb):
            fit = pre_med + slope * (bt[k] - bt[s])
            cost += bw[k] * abs(bl[k] - fit)
        total_rise = slope * (bt[-1] - bt[s])
        cand = (cost, s, pre_med, slope, total_rise)
        if best is None or cost < best[0]:
            best = cand
    return best


def departure_boundary(bt, bl, pre_level, sigma=0.0):
    """First bin after which the level stays departed from pre_level.

    Used to locate a rise's onset: the level may creep, accelerate or slow,
    so instead of trusting a fitted line's break point, walk back from the
    end while bin levels stay above a departure threshold (one dip bin is
    forgiven). The threshold is the larger of 8% of the total rise and
    1.5x the bin noise scale, so a small rise in a noisy series is not
    'departed' from the very first bin. Returns (boundary_time, end_level).
    """
    end_level = median(bl[-3:])
    thresh = pre_level + max(0.08 * (end_level - pre_level), 1.5 * sigma)
    b = len(bl) - 1
    dips = 0
    while b > 0:
        if bl[b - 1] >= thresh:
            b -= 1
        elif dips == 0:
            dips += 1
            b -= 1
        else:
            break
    return bt[b], end_level


def seg_slope(bt, bl, bw, i, j):
    """Weighted least-squares slope of bin levels over bins [i, j)."""
    if j - i < 2:
        return 0.0
    sw = sum(bw[i:j])
    mt = sum(bw[k] * bt[k] for k in range(i, j)) / sw
    ml = sum(bw[k] * bl[k] for k in range(i, j)) / sw
    sxx = sum(bw[k] * (bt[k] - mt) ** 2 for k in range(i, j))
    if sxx <= 0:
        return 0.0
    return sum(bw[k] * (bt[k] - mt) * (bl[k] - ml) for k in range(i, j)) / sxx


# ---------------------------------------------------------------- onset

def refine_onset(at, ay, boundary, pre_level, cross_level, window, pick="first"):
    """Sustained crossing of cross_level near boundary.

    A crossing counts when the reading clears cross_level, the median of
    the next few readings also clears it, and at least one immediate
    neighbour is near the level (an isolated glitch has baseline readings
    on both sides). With pick='first' the earliest such crossing in the
    window wins (right for steps and spikes, whose departures are sharp);
    with pick='closest' the crossing nearest the boundary wins (right for
    rises, whose smooth series can cross early inside a noise cluster).
    Returns the midpoint between the last at-baseline reading and the
    first departed reading (the convention the reference answers use).
    """
    n = len(at)
    lo_t = boundary - window
    hi_t = boundary + window
    cands = []
    for i in range(n):
        if at[i] < lo_t:
            continue
        if at[i] > hi_t:
            break
        if ay[i] >= cross_level:
            nxt = ay[i + 1:i + 5]
            if nxt and median(nxt) < cross_level:
                continue
            near = [ay[j] for j in (i - 1, i + 1) if 0 <= j < n]
            if near and all(y < cross_level - 0.25 for y in near):
                continue
            cands.append(at[0] if i == 0 else 0.5 * (at[i - 1] + at[i]))
            if pick == "first":
                break
    if not cands:
        # No sustained crossing in the window: widen the search to the
        # whole series (a change can hide inside a long inactive gap, so
        # the nearest corroborated crossing may sit far from the boundary)
        # and take the one closest to the boundary.
        for i in range(n):
            if lo_t <= at[i] <= hi_t:
                continue
            if ay[i] >= cross_level:
                nxt = ay[i + 1:i + 5]
                if nxt and median(nxt) < cross_level:
                    continue
                near = [ay[j] for j in (i - 1, i + 1) if 0 <= j < n]
                if near and all(y < cross_level - 0.25 for y in near):
                    continue
                cands.append(at[0] if i == 0 else 0.5 * (at[i - 1] + at[i]))
        if cands:
            return min(cands, key=lambda c: abs(c - boundary))
        # Still nothing: snap the boundary itself to the midpoint of the
        # active readings bracketing it.
        for i in range(n):
            if at[i] >= boundary:
                return boundary if i == 0 else 0.5 * (at[i - 1] + at[i])
        return boundary
    if pick == "closest":
        return min(cands, key=lambda c: abs(c - boundary))
    return cands[0]


# ---------------------------------------------------------------- rule C

def tail_departure(at, ay, base_level, sigma):
    """Detect a rule-C tail: the last 2..5 active readings clearly elevated
    above base_level, everything before them not.

    Returns (count, first_elevated_index) or None.
    """
    n = len(at)
    delta = max(0.30, 4.0 * sigma)
    for k in range(5, 1, -1):
        if n - k < 1:
            continue
        tail = ay[n - k:]
        if all(y > base_level + delta for y in tail):
            if ay[n - k - 1] <= base_level + delta:
                return k, n - k
    return None


# ---------------------------------------------------------------- classifier

def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None

    mask = active_mask(timestamps, values)
    at = [t for t, m in zip(timestamps, mask) if m]
    av = [v for v, m in zip(values, mask) if m]

    # Rule A: fewer than 15 active readings.
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ay = [math.log(v) for v in av]
    env_med = envelope(ay, q=0.5)
    bt, bl, bw = build_bins(at, ay)
    nb = len(bl)
    sigma = noise_scale(bl)
    shift_min = max(0.16, 3.0 * sigma)

    cost0, best1, best2 = best_splits(bl, bw)
    rise = fit_rise(bt, bl, bw)

    def env_cross(boundary, frac):
        """Crossing level on the median-envelope scale: pre-boundary
        envelope level plus frac of the envelope's total rise."""
        pre_e = [e for tt, e in zip(at, env_med) if tt < boundary]
        base_e = median(pre_e) if pre_e else median(env_med)
        end_e = median(env_med[-10:])
        return base_e + frac * (end_e - base_e)

    def confirmed(onset):
        pre = [tt for tt in at if tt < onset]
        post = [tt for tt in at if tt >= onset]
        ok_pre = len(pre) >= 6 and (pre[-1] - pre[0] if len(pre) >= 2 else 0.0) >= 10.0
        ok_post = len(post) >= 7 and (post[-1] - post[0] if len(post) >= 2 else 0.0) >= 14.0
        return ok_pre and ok_post, len(post)

    def rule_c_for(onset, post_count):
        """Whether a candidate change at the very end is a rule-C case."""
        if post_count < 2 or post_count > 5:
            return False
        pre = [tt for tt in at if tt < onset]
        post = [tt for tt in at if tt >= onset]
        if not pre or not post:
            return False
        mid = 0.5 * (pre[-1] + post[0])
        return (at[-1] - mid) < 7.0

    label = None
    onset = None
    win = max(7.0, 0.10 * (at[-1] - at[0]))

    # ---- rule C: an abrupt short elevated tail and nothing before it.
    # Checked before the change hypotheses: a bare tail departure can
    # otherwise be fitted as a rise or step, but with only 2..5 elevated
    # readings and less than 7 days since the departure midpoint the rules
    # call it insufficient data. Guards: the readings just before the tail
    # must sit at the baseline (an abrupt jump, not a gradual rise), and
    # the tail level must not be a return to an earlier high regime.
    base_level = median(ay[:max(5, len(ay) // 2)])
    td = tail_departure(at, ay, base_level, sigma)
    if td is not None:
        k, idx = td
        tail_min = min(ay[idx:])
        abrupt = all(y <= base_level + max(0.15, 2.5 * sigma)
                     for y in ay[max(0, idx - 3):idx])
        earlier_high = sum(1 for y in ay[:idx] if y >= tail_min - 0.05)
        mid = 0.5 * (at[idx - 1] + at[idx])
        if abrupt and earlier_high < 2 and (at[-1] - mid) < 7.0:
            return "insufficient_data", None

    # ---- spike: two splits, middle high, third back near the first
    if best2 is not None:
        c2, s1, s2, m1, m2, m3 = best2
        up = m2 - m1
        down = m2 - m3
        if up >= shift_min and down >= max(shift_min, 0.45 * up) and abs(m3 - m1) <= max(0.16, 0.5 * up):
            boundary = bt[s1]
            cross = 0.5 * (m1 + m2)
            cand = refine_onset(at, ay, boundary, m1, cross, window=win)
            ok, npost = confirmed(cand)
            if ok:
                label, onset = "spike_recovery", cand

    # ---- hockey-stick rise: flat, then a line that keeps rising
    if label is None and rise is not None:
        rcost, s, pre_med, slope, total_rise = rise
        step_beats = (best1 is not None
                      and (best1[3] - best1[2]) >= shift_min and rcost > 1.10 * best1[0])
        if total_rise >= 0.26 and rcost < cost0 and not step_beats:
            boundary, end_level = departure_boundary(bt, bl, pre_med, sigma)
            cross = env_cross(boundary, 0.075)
            cand = refine_onset(at, env_med, boundary, pre_med, cross, window=win,
                                pick="closest")
            ok, npost = confirmed(cand)
            if ok:
                label, onset = "sustained_rise", cand
            elif rule_c_for(cand, npost):
                return "insufficient_data", None

    # ---- one-change hypotheses: step or rise
    if label is None and best1 is not None:
        c1, s1, m_pre, m_post = best1
        shift = m_post - m_pre
        if shift >= shift_min:
            post_slope = seg_slope(bt, bl, bw, s1, nb)
            post_rise = post_slope * max(0.0, bt[-1] - bt[s1])
            boundary = bt[s1]
            if post_rise >= 0.26:
                rboundary, end_level = departure_boundary(bt, bl, m_pre, sigma)
                cross = env_cross(rboundary, 0.075)
                cand = refine_onset(at, env_med, rboundary, m_pre, cross, window=win,
                                    pick="closest")
                ok, npost = confirmed(cand)
                if ok:
                    label, onset = "sustained_rise", cand
            if label is None:
                cross = 0.5 * (m_pre + m_post)
                cand = refine_onset(at, ay, boundary, m_pre, cross, window=win)
                ok, npost = confirmed(cand)
                if ok:
                    # persistence: a 'plateau' whose level keeps returning
                    # to the pre level is a recurring operating level,
                    # not a step to a persistent higher plateau
                    post_bins = bl[s1:]
                    back = sum(1 for x in post_bins
                               if abs(x - m_pre) <= 0.5 * shift)
                    if post_bins and back / len(post_bins) >= 0.30:
                        ok = False
                if ok:
                    label, onset = "step_stable", cand
                elif rule_c_for(cand, npost):
                    return "insufficient_data", None

    # ---- two-stage rise: two splits, both steps up
    if label is None and best2 is not None:
        c2, s1, s2, m1, m2, m3 = best2
        if m2 - m1 >= shift_min and m3 - m2 >= 0.7 * shift_min:
            boundary = bt[s1]
            cross = env_cross(boundary, 0.075)
            cand = refine_onset(at, env_med, boundary, m1, cross, window=win,
                                pick="closest")
            ok, npost = confirmed(cand)
            if ok:
                label, onset = "sustained_rise", cand

    if label is not None:
        return label, onset

    return "no_change", None


# ---------------------------------------------------------------- entry point

def solve_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    timestamps = [float(x) for x in data["timestamps"]]
    values = [float(x) for x in data["values"]]
    label, onset = classify(timestamps, values)
    if label in CHANGE_LABELS:
        onset = round(float(onset), 4)
        onset = min(max(onset, timestamps[0]), timestamps[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(fn for fn in os.listdir(INPUT_DIR) if fn.endswith(".in"))
    for name in names:
        result = solve_file(os.path.join(INPUT_DIR, name))
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
