"""0/1 Knapsack Blitz: exact solver, fastest CPU wins. (v2)

Reads one batch of knapsack instances from /input/<id>.in and writes one
answer line per case to /output/<id>.out.  Pure Python 3.13 standard
library, deterministic, no network, no threads.

Input format: first line T, then per case a line "N W" followed by N lines
"weight value".  Every answer is the exact optimal total value.

Method, chosen per case by a measured cost model (see solve_case):
  * all usable items fit -> their total value (O(n));
  * capacity DP over W, packed into one big int (SWAR): each field holds
    the best value for that weight, 12 big-int ops per item, C-speed.
    The field width is the tighter of two bounds on any feasible value
    (total value, and max-items-that-fit x max value);
  * value DP over the total value, same packing (min weight per value),
    with the field width adapted to the largest weight that can occur
    instead of a fixed 62 bits;
  * meet in the middle for n <= 30 with huge W / huge values: subset sums
    are enumerated as single packed integers (weight << VB) | value, so
    the sort that dominates this method compares ints, not tuples;
  * Pareto-frontier DP as an exact fallback (never needed on the
    guaranteed bounds, kept as a safety net).

Every case of this competition meets at least one of four bounds
(n*W <= 2e6, n*sum(values) <= 2e6, n <= 30, or every usable item fits),
so the dispatch always finds a fast exact method.

v2 changes vs v1 (same answers on every input, verified by the trials):
  * meet_in_middle: packed-int enumeration + int sort (~38% faster);
  * val_swar: adaptive field width from the weight bound (~28% faster);
  * cap_swar: field width from the count x max-value bound (~9% faster
    on small-W / huge-value shapes, neutral elsewhere);
  * solve_all: pairs built in one zip pass, no ws/vs slice copies.
"""

import os
from bisect import bisect_right
from operator import itemgetter

# Cost model (microseconds), calibrated on this machine against the
# three methods; used only to pick the cheapest exact method per case.
_CAP_BASE_US = 0.8
_CAP_PER_BIT_US = 0.00045
_VAL_BASE_US = 5.0
_VAL_PER_BIT_US = 0.00045
_MITM_PER_SUBSET_US = 1.2

_BOUND = 2000000  # the competition's n*W / n*sum(v) bound


def cap_swar(items, W, total_value):
    """Max value by capacity DP, SWAR-packed into one big integer.

    Field w (B bits) holds the best value achievable with weight at most
    w.  Per item: shift the packed state by the item's weight, add its
    value to every field at or above that weight, take the elementwise
    max with the old state.  The elementwise max uses one guard bit per
    field: (a | M) - b leaves the guard set exactly where a >= b.

    B is set by the smaller of two valid bounds on any field's value:
    the total value, and (W // min_weight) * max_value -- at most that
    many items can fit, each worth at most max_value.  Zero-weight items
    make the count bound useless, so it is skipped then.
    """
    if items:
        # Only worth scanning for the bound when the DP itself is big
        # enough for a narrower field to pay for the two passes: on
        # hundreds of tiny cases the scan would cost more than it saves.
        b_est = total_value.bit_length() + 1
        if len(items) * (W + 1) * b_est > 500000:
            min_w = min(map(itemgetter(0), items))
            if min_w:
                max_v = max(map(itemgetter(1), items))
                bound = (W // min_w) * max_v
                if bound < total_value:
                    total_value = bound
    B = total_value.bit_length() + 1
    if B < 2:
        B = 2
    fields = W + 1
    ALL = (1 << (B * fields)) - 1
    ONE = (1 << B) - 1
    REP = ALL // ONE
    M = REP << (B - 1)
    P = 0
    high_mask = {}
    for wi, vi in items:
        H = high_mask.get(wi)
        if H is None:
            H = ALL ^ ((1 << (B * wi)) - 1)
            high_mask[wi] = H
        shifted = P << (B * wi)
        added = shifted + ((vi * REP) & H)
        d = (added | M) - P
        ge = ((d & M) >> (B - 1)) * ONE  # all-ones where added >= P
        P = (added & ge) | (P & (ALL ^ ge))
    return (P >> (B * W)) & ONE


def val_swar(items, W, total_value):
    """Max value by value DP, SWAR-packed into one big integer.

    Field v (B bits) holds the minimum weight achieving value exactly v
    (INF when unreachable).  Per item: shift by the item's value, add its
    weight to every field at or above that value, take the elementwise
    min.  Low fields (below the item's value) are set to INF, never 0:
    a 0 there would wrongly claim the value at zero weight.  The answer
    is the highest field whose weight is at most W, found with one more
    packed comparison.

    B adapts to the largest weight that can occur: with L = max(W, max
    item weight), B = L.bit_length() + 2 and INF = 2 ** (B - 2).  That
    keeps INF > W (unreachable stays unreachable) and INF + any item
    weight below 2 ** (B - 1) (no value ever touches its guard bit),
    while shrinking the packed integer whenever W is far below 2 ** 60.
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
            H = ALL ^ ((1 << (B * vi)) - 1)
            LOWINF = INF * (((1 << (B * vi)) - 1) // ONE)
            ent = (H, LOWINF)
            masks[vi] = ent
        H, LOWINF = ent
        shifted = P << (B * vi)
        added = shifted + ((wi * REP) & H) + LOWINF
        d = (P | M) - added
        ge = ((d & M) >> (B - 1)) * ONE  # all-ones where P >= added
        P = (added & ge) | (P & (ALL ^ ge))
    WREP = W * REP
    d = (WREP | M) - P
    bits = (d & M) >> (B - 1)  # bit 0 of each field: field weight <= W
    return (bits.bit_length() - 1) // B


def meet_in_middle(items, W):
    """Exact optimum by splitting the items in two halves.

    Subset sums are enumerated as single packed integers,
    key = (weight << VB) | value, with VB wide enough that no subset's
    value can carry into the weight bits (VB = bit_length of the total
    value).  Packing makes the dominant step -- sorting the second half
    -- compare ints instead of tuples, and lets the enumeration itself
    run as one list comprehension per item instead of two.  The second
    half is then pruned to its Pareto frontier (sorted by weight, keep
    strictly increasing values) and every first-half subset binary
    searches its best partner.  Halves are disjoint item sets, so
    dropping a dominated subset on either side is exact.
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


def pareto(items, W):
    """Exact optimum by Pareto-frontier DP (fallback, always correct).

    Keeps the list of (weight, value) pairs no other pair beats, merging
    in each item.  Only used when no bounded method applies, which the
    competition's bounds say never happens; kept as a safety net.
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
    if best == 0:
        return cap_swar(pairs, W, sumv)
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
