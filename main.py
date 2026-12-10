"""0/1 Knapsack Blitz: exact solver, fastest CPU wins. (v3)

Reads one batch of knapsack instances from /input/<id>.in and writes one
answer line per case to /output/<id>.out.  Pure Python 3.13 standard
library, deterministic, no network, no threads.

Input format: first line T, then per case a line "N W" followed by N lines
"weight value".  Every answer is the exact optimal total value.

Method, chosen per case (see solve_case):
  * all usable items fit -> their total value (O(n));
  * when there are far more items than capacity slots, items are first
    thinned per weight: a feasible set holds at most W // w items of
    weight w, so only the W // w most valuable of each weight can ever
    be used (exact, and it collapses e.g. 20,000 items at W = 60 to a
    few hundred);
  * branch and bound over items sorted by value/weight, with the
    fractional-knapsack (LP) bound, when the LP "core" is small: the
    core is the set of items whose reduced cost |v - lambda*w| (lambda
    = break item's efficiency) is below the LP-minus-greedy gap.  On
    the measured shapes a core of at most 24 finishes in at most a few
    thousand nodes, while strongly correlated shapes (core 26+) are
    exactly the ones branch and bound is bad at, so those skip it.
    A node cap bounds the waste if the prediction ever misses: past
    the cap the exact fallback below takes over;
  * capacity DP over W, packed into one big int (SWAR): each field
    holds the best value for that weight, a dozen big-int ops per item
    at C speed.  The field width follows the tightest known bound on
    any feasible value (total value, count x max value, or the LP
    bound when the branch-and-bound probe computed one);
  * value DP over the total value, same packing (min weight per
    value), field width adapted to the largest weight that can occur;
  * meet in the middle for n <= 30 with huge W / huge values: subset
    sums are enumerated as single packed integers (weight << VB) |
    value, so the dominant sort compares ints, not tuples;
  * Pareto-frontier DP as an exact fallback (never needed on the
    guaranteed bounds, kept as a safety net).

Every case of this competition meets at least one of four bounds
(n*W <= 2e6, n*sum(values) <= 2e6, n <= 30, or every usable item fits),
so the dispatch always finds a fast exact method.

v3 changes vs v2 (same answers on every input, verified by the trials):
  * per-weight top-k thinning before dispatch (the W = 60 / n = 20,000
    shape drops from 20,000 DP items to ~260);
  * core-gated branch and bound ahead of the DP/MITM dispatch (the
    random MITM, W = 4,000 and 20-case shapes finish in hundreds of
    nodes instead of a full DP table / subset enumeration);
  * SWAR select with fewer big-int passes: the per-weight replicated
    addend is pre-masked once per distinct weight/value, the
    guard-bit mask is expanded by one shift and subtract instead of a
    multiply, and the elementwise max/min is an xor-select;
  * capacity-DP field width also bounded by the LP bound.
"""

import os
from bisect import bisect_right
from operator import itemgetter

# Cost model (microseconds), calibrated against the three bounded
# methods; used only to pick the cheapest exact fallback per case and
# to decide whether a branch-and-bound probe is worth its sort.
_CAP_BASE_US = 0.8
_CAP_PER_BIT_US = 0.00045
_VAL_BASE_US = 5.0
_VAL_PER_BIT_US = 0.00045
_MITM_PER_SUBSET_US = 1.2

_BOUND = 2000000  # the competition's n*W / n*sum(v) bound
_CORE_MAX = 24    # largest LP core trusted to branch and bound
_NODE_CAP = 30000  # abort branch and bound past this, use the fallback


def cap_swar(items, W, bound):
    """Max value by capacity DP, SWAR-packed into one big integer.

    Field w (B bits) holds the best value achievable with weight at
    most w.  Per item: shift the packed state by the item's weight,
    add its value to every field at or above that weight, take the
    elementwise max with the old state.  The elementwise max uses one
    guard bit per field: (a | M) - b leaves the guard set exactly
    where a >= b, and subtracting the guard bits shifted down by B-1
    expands them into a select mask over the value bits (the expanded
    intervals are disjoint, so the subtraction cannot carry between
    fields).  The select itself is P ^ ((P ^ added) & mask).

    `bound` is a proven upper bound on any field's value (the caller
    passes the tightest it knows); B is set so bound < 2 ** (B - 1),
    keeping every value clear of its guard bit.  A second bound,
    (W // min_weight) * max_value, is folded in here when the DP is
    big enough for the scan to pay for itself.
    """
    if items:
        b_est = bound.bit_length() + 1
        if len(items) * (W + 1) * b_est > 500000:
            min_w = min(map(itemgetter(0), items))
            if min_w:
                max_v = max(map(itemgetter(1), items))
                count_bound = (W // min_w) * max_v
                if count_bound < bound:
                    bound = count_bound
    B = bound.bit_length() + 1
    if B < 2:
        B = 2
    fields = W + 1
    ALL = (1 << (B * fields)) - 1
    ONE = (1 << B) - 1
    REP = ALL // ONE
    M = REP << (B - 1)
    P = 0
    addends = {}
    for wi, vi in items:
        rep_h = addends.get(wi)
        if rep_h is None:
            # REP with the field-start bits below wi cleared (the
            # quotient is exactly those bits): vi * rep_h adds vi to
            # exactly the fields the shifted state can reach.
            rep_h = REP - ((1 << (B * wi)) - 1) // ONE
            addends[wi] = rep_h
        added = (P << (B * wi)) + vi * rep_h
        d = (added | M) - P
        g = d & M
        mask = g - (g >> (B - 1))  # value bits set where added >= P
        P = P ^ ((P ^ added) & mask)
    return (P >> (B * W)) & ONE


def val_swar(items, W, total_value):
    """Max value by value DP, SWAR-packed into one big integer.

    Field v (B bits) holds the minimum weight achieving value exactly
    v (INF when unreachable).  Per item: shift by the item's value,
    add its weight to every field at or above that value, take the
    elementwise min.  Low fields (below the item's value) are set to
    INF, never 0: a 0 there would wrongly claim the value at zero
    weight.  The answer is the highest field whose weight is at most
    W, found with one more packed comparison.

    B adapts to the largest weight that can occur: with
    L = max(W, max item weight), B = L.bit_length() + 2 and
    INF = 2 ** (B - 2).  That keeps INF > W (unreachable stays
    unreachable) and INF + any item weight below 2 ** (B - 1) (no
    value ever touches its guard bit), while shrinking the packed
    integer whenever W is far below 2 ** 60.
    """
    max_w = 0
    for w, v in items:
        if w > max_w:
            max_w = w
    L = W if W > max_w else max_w
    B = L.bit_length() + 2
    if B < 2:
        B = 2
    INF = 1 << (B - 2)
    fields = total_value + 1
    ALL = (1 << (B * fields)) - 1
    ONE = (1 << B) - 1
    REP = ALL // ONE
    M = REP << (B - 1)
    P = INF * (REP - 1)  # field 0 is 0, every other field INF
    masks = {}
    for wi, vi in items:
        ent = masks.get(vi)
        if ent is None:
            low = (1 << (B * vi)) - 1
            rep_h = REP - (low // ONE)
            low_inf = INF * (low // ONE)
            ent = (rep_h, low_inf)
            masks[vi] = ent
        rep_h, low_inf = ent
        added = (P << (B * vi)) + wi * rep_h + low_inf
        d = (P | M) - added
        g = d & M
        mask = g - (g >> (B - 1))  # value bits set where P >= added
        P = P ^ ((P ^ added) & mask)
    WREP = W * REP
    d = (WREP | M) - P
    bits = (d & M) >> (B - 1)  # bit 0 of each field: field weight <= W
    return (bits.bit_length() - 1) // B


def meet_in_middle(items, W):
    """Exact optimum by splitting the items in two halves.

    Subset sums are enumerated as single packed integers,
    key = (weight << VB) | value, with VB wide enough that no subset's
    value can carry into the weight bits (VB = bit_length of the total
    value).  Packing makes the dominant step -- sorting the second
    half -- compare ints instead of tuples, and lets the enumeration
    itself run as one list comprehension per item instead of two.
    The second half is then pruned to its Pareto frontier (sorted by
    weight, keep strictly increasing values) and every first-half
    subset binary searches its best partner.  Halves are disjoint
    item sets, so dropping a dominated subset on either side is exact.
    """
    n = len(items)
    half = n // 2
    first = items[:half]
    second = items[half:]
    total_v = 0
    for _, v in items:
        total_v += v
    VB = total_v.bit_length()
    if VB < 1:
        VB = 1
    MASK = (1 << VB) - 1

    def packed_sums(part):
        keys = [0]
        for w, v in part:
            c = (w << VB) | v
            keys += [k + c for k in keys]
        return keys

    first_keys = packed_sums(first)
    second_keys = packed_sums(second)
    second_keys.sort()
    fw = []
    fv = []
    best = -1
    for k in second_keys:
        v = k & MASK
        if v > best:
            best = v
            fw.append(k >> VB)
            fv.append(v)
    ans = 0
    br = bisect_right
    for k in first_keys:
        w = k >> VB
        if w > W:
            continue
        i = br(fw, W - w) - 1
        if i >= 0:
            t = (k & MASK) + fv[i]
            if t > ans:
                ans = t
    return ans


def branch_and_bound(items, W):
    """Exact optimum by DFS branch and bound, or None past the node cap.

    `items` must already be sorted by value/weight descending.  The
    bound at a node is the fractional-knapsack relaxation of the
    remaining items, read off prefix sums with one binary search:
    whole items while they fit, then a fraction of the break item.
    The incumbent starts at the greedy fill.  Floats appear only in
    the bound: values stay below 2 ** 53, so the bound's error is far
    under 1, and a node is pruned only when its bound is at most the
    incumbent -- an integer optimum above the incumbent would need a
    true bound of at least incumbent + 1, which no rounding here can
    hide.  Returning None means "not proven within the node cap"; the
    caller then runs an exact fallback, so the cap can only cost
    time, never correctness.
    """
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    cap = W
    best = 0
    for w, v in items:
        if w <= cap:
            cap -= w
            best += v
    nodes = 0
    stack = [(0, W, 0)]
    br = bisect_right
    while stack:
        i, cap, val = stack.pop()
        nodes += 1
        if nodes > _NODE_CAP:
            return None
        if val > best:
            best = val
        if i >= n:
            continue
        j = br(pw, pw[i] + cap, i, n + 1) - 1
        bound = val + (pv[j] - pv[i])
        if j < n:
            bound += vs[j] * (cap - (pw[j] - pw[i])) / ws[j]
        if bound <= best:
            continue
        stack.append((i + 1, cap, val))
        if ws[i] <= cap:
            stack.append((i + 1, cap - ws[i], val + vs[i]))
    return best


def pareto(items, W):
    """Exact optimum by Pareto-frontier DP (fallback, always correct).

    Keeps the list of (weight, value) pairs no other pair beats,
    merging in each item.  Only used when no bounded method applies,
    which the competition's bounds say never happens; kept as a
    safety net.
    """
    frontier = [(0, 0)]
    for wi, vi in items:
        shifted = [(w + wi, v + vi) for w, v in frontier if w + wi <= W]
        merged = sorted(frontier + shifted)
        pruned = []
        best = -1
        for w, v in merged:
            if v > best:
                best = v
                pruned.append((w, v))
        frontier = pruned
    return frontier[-1][1]


def thin_by_weight(pairs, W):
    """Drop items no feasible set can contain, grouped by weight.

    A feasible set holds at most W // w items of weight w, so for
    each weight only the W // w most valuable items can appear in an
    optimum; the rest are dead weight for every method downstream.
    Zero-weight items (outside the stated bounds, handled anyway)
    are all kept.
    """
    by_weight = {}
    for w, v in pairs:
        bucket = by_weight.get(w)
        if bucket is None:
            by_weight[w] = [v]
        else:
            bucket.append(v)
    kept = []
    for w, values in by_weight.items():
        if w:
            k = W // w
            if len(values) > k:
                values.sort(reverse=True)
                del values[k:]
        kept += [(w, v) for v in values]
    return kept


def solve_case(pairs, W):
    """Exact optimum for one case; pairs are usable items (w <= W, v > 0)."""
    if not pairs:
        return 0
    sumw = 0
    sumv = 0
    for w, v in pairs:
        sumw += w
        sumv += v
    if sumw <= W:
        return sumv
    # Thinning pays when items vastly outnumber capacity slots; the
    # gate keeps its dict pass off shapes that cannot benefit.
    if len(pairs) >= 500 and len(pairs) > 8 * (W + 1):
        pairs = thin_by_weight(pairs, W)
        sumw = 0
        sumv = 0
        for w, v in pairs:
            sumw += w
            sumv += v
        if sumw <= W:
            return sumv
    n = len(pairs)
    best = -1
    best_cost = float("inf")
    if n * W <= _BOUND:
        b = sumv.bit_length() + 1
        if b < 2:
            b = 2
        cost = n * (_CAP_BASE_US + (W + 1) * b * _CAP_PER_BIT_US)
        best, best_cost = 0, cost
    if n * sumv <= _BOUND:
        cost = n * (_VAL_BASE_US + (sumv + 1) * 62 * _VAL_PER_BIT_US)
        if cost < best_cost:
            best, best_cost = 1, cost
    if n <= 30:
        cost = (1 << (n // 2)) * _MITM_PER_SUBSET_US
        if cost < best_cost:
            best, best_cost = 2, cost
    bound = sumv
    # Branch-and-bound probe: worth its efficiency sort only when the
    # fallback it might replace is expensive and the case is big
    # enough for the sort to amortise.  The probe also yields the LP
    # bound, which narrows the capacity DP's fields if we fall back.
    if n >= 24 and best_cost >= 200.0 and min(map(itemgetter(0), pairs)) > 0:
        ordered = sorted(pairs, key=lambda p: -p[1] / p[0])
        cap = W
        greedy = 0
        for w, v in ordered:
            if w <= cap:
                cap -= w
                greedy += v
        cap = W
        lp = 0.0
        lam = 0.0
        for w, v in ordered:
            if w <= cap:
                cap -= w
                lp += v
            else:
                lp += v * cap / w
                lam = v / w
                break
        # int(lp) + 1 still bounds the optimum: lp's float error is
        # far below 1 at these magnitudes, and the optimum is an
        # integer at most the true LP value.
        lp_bound = int(lp) + 1
        if lp_bound < bound:
            bound = lp_bound
        gap = lp - greedy
        core = 0
        for w, v in ordered:
            if abs(v - lam * w) < gap:
                core += 1
                if core > _CORE_MAX:
                    break
        if core <= _CORE_MAX:
            answer = branch_and_bound(ordered, W)
            if answer is not None:
                return answer
    if best == 0:
        return cap_swar(pairs, W, bound)
    if best == 1:
        return val_swar(pairs, W, sumv)
    if best == 2:
        return meet_in_middle(pairs, W)
    return pareto(pairs, W)


def solve_all(nums):
    """Solve a whole batch given as a flat list of ints; returns answers."""
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        flat = nums[p:p + 2 * n]
        p += 2 * n
        pairs = [(w, v) for w, v in zip(*[iter(flat)] * 2) if w <= W and v > 0]
        out.append(str(solve_case(pairs, W)))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except FileNotFoundError:
        return
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    answers = solve_all(list(map(int, data.split())))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "wb") as f:
        f.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
