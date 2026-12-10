"""Exact 0/1 knapsack solver (Python 3.13, stdlib only).

Reads the batch from the single file in /input and writes one answer per
case to /output/<id>.out.  Per case it picks the cheapest exact method the
case's bounds allow: all-fit sum, meet-in-the-middle (n <= 30), a DP over
capacities, or a DP over values.  Items heavier than the capacity and
zero-value items are dropped first (neither can help an optimal solution);
every other item is kept, because naive "domination" removal is wrong for
0/1 knapsack (two items can both belong to the optimum even when one looks
dominated by the other).
"""

import os
from bisect import bisect_right

INF = 1 << 62


def cap_dp(items, W):
    """Max value with capacity W; items is a list of (weight, value)."""
    totw = 0
    for w, _v in items:
        totw += w
    W = W if W < totw else totw
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c - w] + v) for c in w..W; the right-hand
        # side is built fully before the slice assignment lands, so the
        # read of dp[c - w] always sees the pre-item row.  The update must
        # cover the whole range every item: restricting it to the weight
        # reached so far leaves dp[c] stale above that frontier, and a
        # later item then reads a wrong dp[c - w] (a subset of weight 9
        # recorded only at dp[9] would be missed when asking dp[13]).
        dp[w:] = [a if a >= b else b
                  for a, b in zip(dp[w:], map(v.__add__, dp[:W + 1 - w]))]
    return dp[W]


def val_dp(items, W, total_v):
    """Max value with capacity W; dp[x] = min weight reaching value x."""
    S = total_v
    dp = [INF] * (S + 1)
    dp[0] = 0
    lim = 0
    for w, v in items:
        lim += v
        if lim > S:
            lim = S
        hi = lim + 1
        dp[v:hi] = [a if a <= b else b
                    for a, b in zip(dp[v:hi], map(w.__add__, dp[:hi - v]))]
    for x in range(S, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(items, W):
    """All (weight, value) pairs of subsets whose weight fits in W."""
    subs = [(0, 0)]
    for w, v in items:
        subs += [(tw + w, tv + v) for tw, tv in subs if tw + w <= W]
    return subs


def mitm(items, W):
    """Meet in the middle for at most 30 items."""
    h = len(items) // 2
    left = _subsets(items[:h], W)
    left.sort()
    # Pareto-prune: keep pairs whose value beats every lighter pair.
    pw = []
    pv = []
    best = -1
    for tw, tv in left:
        if tv > best:
            best = tv
            pw.append(tw)
            pv.append(tv)
    ans = pv[-1] if pv else 0
    for tw, tv in _subsets(items[h:], W):
        i = bisect_right(pw, W - tw) - 1
        if i >= 0:
            tot = tv + pv[i]
            if tot > ans:
                ans = tot
    return ans


def frontier_dp(items, W):
    """Sparse Pareto-frontier DP; exact fallback when no dense DP fits."""
    fr = [(0, 0)]
    for w, v in items:
        cand = [(tw + w, tv + v) for tw, tv in fr if tw + w <= W]
        merged = sorted(fr + cand)
        fr = []
        best = -1
        for tw, tv in merged:
            if tv > best:
                best = tv
                fr.append((tw, tv))
    return fr[-1][1] if fr else 0


def solve_one(items, W):
    """items: usable (weight <= W, value > 0) pairs. Returns max value."""
    totw = 0
    totv = 0
    for w, v in items:
        totw += w
        totv += v
    if totw <= W:
        return totv
    n = len(items)
    if n == 0:
        return 0
    totw = 0
    totv = 0
    for w, v in items:
        totw += w
        totv += v
    cap_cost = n * (W if W < totw else totw)
    val_cost = n * totv
    if n <= 30:
        # Meet-in-the-middle work is ~2^(n/2) subset builds per half;
        # use it when it is clearly cheaper than either dense DP.
        mitm_cost = (1 << (n // 2)) + (1 << (n - n // 2))
        if mitm_cost * 4 <= cap_cost and mitm_cost * 4 <= val_cost:
            return mitm(items, W)
    if cap_cost <= val_cost and cap_cost <= 2_000_000:
        return cap_dp(items, W)
    if val_cost <= 2_000_000:
        return val_dp(items, W, totv)
    if n <= 30:
        return mitm(items, W)
    return frontier_dp(items, W)


def main():
    # The harness mounts the case at /input and /output in the grader and
    # passes the same paths in MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR; the
    # local process driver points those variables at host scratch dirs
    # instead, so read the variables first and fall back to the mounts.
    # (Reading the literal paths only works where the mounts are real.)
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = sorted(os.listdir(in_dir))
    name = next(n for n in names if n.endswith('.in'))
    with open(in_dir + '/' + name, 'rb') as f:
        nums = list(map(int, f.read().split()))
    t = nums[0]
    j = 1
    out = []
    for _ in range(t):
        n_in, W = nums[j], nums[j + 1]
        j += 2
        if W == 0 or n_in == 0:
            j += 2 * n_in
            out.append('0')
            continue
        # No item is dropped here beyond the usable/positive filter above:
        # naive "domination" removal is WRONG for 0/1 knapsack (e.g. W=10,
        # items (4,40) and (6,30): the optimum takes both, even though the
        # second looks dominated by the first), and neither is same-weight
        # dedup (two equal-weight items can both be taken).
        items = [(w, v) for w, v in
                 zip(nums[j:j + 2 * n_in:2], nums[j + 1:j + 2 * n_in:2])
                 if w <= W and v]
        j += 2 * n_in
        out.append(str(solve_one(items, W)))
    stem = name[:-3]
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + '/' + stem + '.out', 'w') as f:
        f.write('\n'.join(out))
        f.write('\n')


if __name__ == '__main__':
    main()
