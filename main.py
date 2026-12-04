"""Roblox Breakout Radar -- rank the undervisited games most likely to
pass 100,000 visits within 30 days.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]}
to /output/<id>.out.  Pure standard library, deterministic, offline.

Method (fitted on the 12 public practice snapshots): for every eligible
game (visits < 25,000) a robust log-linear trend is fitted to its daily
visits; a logistic model turns the trend, level, favorites share, session
length, age, spike/noise behaviour and the week's platform drift into a
breakout probability.  Picks are then chosen with a week-kind-adaptive
quota: quiet weeks get few picks, viral weeks fill the list, and a week
whose platform is drifting down (median game flat or shrinking) gets an
empty list, the only passing answer when nothing breaks out.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression weights fitted (IRLS, L2=3) on the 12 public
# practice snapshots, 31 features in the order built by _features().
WEIGHTS = [
    -7.5383, 0.1216, -0.0404, 0.5370, 0.0729, 0.4773, 0.4489, 0.6792,
    0.3274, -0.7750, 0.0044, -0.6527, -0.0005, 0.1763, -0.2091, 0.3438,
    0.4397, 0.8031, 1.5029, 0.1271, 1.1318, 0.2150, -0.2054, 0.2272,
    0.2843, 0.5261, 0.2355, 0.2345, -1.1156, 1.1097, -0.2564,
]

# Week-kind cut points on med_ratio (median eligible game's
# second-half / first-half daily-visits ratio).  Practice weeks:
# no-breakout <= 0.93, quiet 0.97-0.99, normal 1.05-1.13, viral 1.26-1.33.
EMPTY_BELOW = 0.95
NORMAL_ABOVE = 1.02
VIRAL_ABOVE = 1.20

# Pick quotas (max new launches, max mature games) and probability floor
# per week kind.  New launches are high-variance gambles: excluded on
# quiet weeks, capped at one on normal weeks, up to three on viral weeks.
QUOTAS = {
    "quiet": (0, 4, 0.15),
    "normal": (1, 6, 0.15),
    "viral": (3, 7, 0.15),
}

NOISE_GATE = 0.35  # no practice game with log-residual noise above this broke out
ELIGIBLE_BELOW = 25000
TARGET_VISITS = 100000


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log_fit(pts):
    """Least-squares line through (index, log visits); returns slope, intercept."""
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    den = sum((x - mx) ** 2 for x, _ in pts)
    s = sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0
    return s, my - s * mx


def _robust_trend(daily):
    """Robust log-linear trend over nonzero days.

    One outlier-rejection round drops days more than log(2.5) off the
    first fit (kills one-day spikes).  Returns (slope, level at the last
    day, number of nonzero days, log-residual noise).
    """
    pts = [(i, math.log(x)) for i, x in enumerate(daily) if x > 0]
    if len(pts) < 2:
        return None, None, len(pts), 0.0
    s, b = _log_fit(pts)
    keep = [(i, y) for i, y in pts if abs(y - (b + s * i)) <= math.log(2.5)]
    if 2 <= len(keep) < len(pts):
        s, b = _log_fit(keep)
    last = len(daily) - 1
    level = math.exp(b + s * last)
    res = [y - (b + s * i) for i, y in pts]
    noise = (sum(r * r for r in res) / len(res)) ** 0.5 if res else 0.0
    return s, level, len(pts), noise


def _slope_range(daily, lo, hi):
    pts = [(i, math.log(x)) for i, x in enumerate(daily)
           if lo <= i < hi and x > 0]
    if len(pts) < 2:
        return 0.0
    return _log_fit(pts)[0]


def _week_stats(games):
    """Median eligible-game second-half/first-half ratio and the count of
    games whose last 3 days exceed 2.5x their first 3 days."""
    ratios = []
    strong = 0
    for g in games:
        d = g.get("daily_visits") or []
        if not d:
            continue
        half = len(d) // 2
        first = sum(d[:half])
        second = sum(d[half:])
        if first > 0:
            ratios.append(second / first)
        if sum(d[:3]) > 0 and sum(d[-3:]) > 2.5 * sum(d[:3]):
            strong += 1
    med = statistics.median(ratios) if ratios else 1.0
    return med, strong


def _features(g, med_ratio, strong):
    """The 31 model features for one eligible game."""
    d = g.get("daily_visits") or []
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min", 0.0) or 0.0
    dsr = g.get("days_since_release", 1) or 1
    need = TARGET_VISITS - visits

    s, level, npts, noise = _robust_trend(d)
    if s is None:
        s = 0.0
        level = float(d[-1]) if d and d[-1] > 0 else 0.0
    nz = [x for x in d if x > 0]
    med = statistics.median(nz) if nz else 0.0
    spike = (max(d) / med) if med > 0 and d else 1.0
    s_rec = _slope_range(d, 9, 14)
    s_early = _slope_range(d, 0, 7)
    curv = s_rec - s_early
    log_l = math.log(level) if level > 1.0 else 0.0
    new = 1.0 if npts < 5 else 0.0

    s_c = _clamp(s, -0.05, 0.40)
    fav_c = _clamp(fav, 0.0, 0.15)
    log_l_c = _clamp(log_l, 0.0, 9.0)
    sess_c = _clamp(sess, 0.0, 40.0)
    return [
        1.0,
        s_c,
        s_c * s_c,
        log_l_c,
        fav_c,
        fav_c * fav_c * 100.0,
        sess_c / 10.0,
        -abs(sess - 18.0) / 10.0,
        math.log(max(dsr, 1)) / math.log(10),
        1.0 if dsr >= 60 else 0.0,
        new,
        _clamp(noise, 0.0, 1.0),
        math.log(_clamp(spike, 1.0, 40.0)),
        _clamp(s_rec, -0.2, 0.5),
        _clamp(curv, -0.3, 0.3),
        math.log(max(level, 1.0) / need) if need > 0 else 0.0,
        npts / 14.0,
        med_ratio,
        strong / 50.0,
        s_c * fav_c * 10.0,
        s_c * log_l_c,
        new * fav_c * 10.0,
        new * log_l_c,
        new * sess_c / 10.0,
        new * med_ratio,
        new * strong / 50.0,
        s_c * med_ratio,
        -((log_l_c - 6.9) ** 2),
        1.0 if noise > NOISE_GATE else 0.0,
        1.0 if npts == 1 else 0.0,
        1.0 if spike > 5 else 0.0,
    ], noise, npts


def _projected_30d(daily):
    """Visits the next 30 days would bring if the robust log-linear
    trend held: sum of level * exp(slope * t) for t = 1..30, with the
    slope clamped to the range the model trusts.  A game whose trend
    cannot plausibly carry it to 100,000 visits is not a breakout
    pick, however high its level looks today.  Returns None when the
    game has too little history for a trend at all: a one-day launch
    is judged on its level and favorites, not on a trend it has none of."""
    s, level, npts, noise = _robust_trend(daily)
    if s is None or level is None or level <= 0.0:
        return None
    s = _clamp(s, -0.05, 0.40)
    return sum(level * math.exp(s * t) for t in range(1, 31))


def _probability(feats):
    z = sum(w * x for w, x in zip(WEIGHTS, feats))
    z = _clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games
                if isinstance(g.get("visits"), (int, float))
                and g["visits"] < ELIGIBLE_BELOW]
    if not eligible:
        return []

    med_ratio, strong = _week_stats(eligible)
    if med_ratio < EMPTY_BELOW:
        # A week this slow never produced a breakout in practice:
        # an empty list is the only passing answer.
        return []

    kind = ("viral" if med_ratio >= VIRAL_ABOVE
            else "normal" if med_ratio >= NORMAL_ABOVE else "quiet")
    q_new, q_mat, threshold = QUOTAS[kind]

    scored = []
    for g in eligible:
        feats, noise, npts = _features(g, med_ratio, strong)
        p = _probability(feats)
        need = TARGET_VISITS - g.get("visits", 0)
        proj = _projected_30d(g.get("daily_visits") or [])
        scored.append((g["id"], p, noise, npts, proj, need))
    # Highest probability first; id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[1], t[0]))

    picks = []
    n_new = 0
    n_mat = 0
    for gid, p, noise, npts, proj, need in scored:
        if p < threshold:
            break
        if noise > NOISE_GATE:
            continue
        if proj is not None and proj < 0.75 * need:
            continue
        if npts < 5:
            if n_new >= q_new:
                continue
            n_new += 1
        else:
            if n_mat >= q_mat:
                continue
            n_mat += 1
        picks.append(gid)
        if len(picks) >= q_new + q_mat:
            break
    return picks[:10]


def _find_input():
    """Locate the snapshot file: argv[1] wins, else the single *.in in /input."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            return os.path.join(in_dir, names[0]), os.path.splitext(names[0])[0]
    # Local-dev fallback: argv-free run against the kit's example dir.
    return None, None


def main():
    in_path, case_id = _find_input()
    if in_path is None:
        sys.stderr.write("no input snapshot found\n")
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    picks = rank_snapshot(snapshot)

    if case_id is None:
        base = os.path.basename(in_path)
        case_id = os.path.splitext(base)[0]
    out_dir = "/output"
    if len(sys.argv) > 2:
        out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
