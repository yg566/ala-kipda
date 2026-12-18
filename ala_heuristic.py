"""
Activity Location Assignment (ALA) heuristic -- implementation of Algorithm 1
(Sections 2.3-2.4) for the KIPDA region.

Usage:
    python ala_heuristic.py --pop synthetic_resampled.rds --dir ~/Downloads --out ./ala_out

Inputs (in --dir unless given as full paths):
    zone_ids.csv, candidate_zones.csv,
    HBW_matrix_calibrated.csv, HBO_matrix_calibrated.csv, NHB_matrix_calibrated.csv
    synthetic population (.rds or .csv) with person_id, home_TAZ, activity_chain

Outputs (in --out):
    agent_assignment.csv   one row per agent: chain, TAZ per activity, flag, reason
    trips.csv              one row per assigned trip: origin/dest TAZ, trip type
    table6_matrix_level.csv, table7_volume_bins.csv, run_log.txt
"""
import argparse, os, re, sys, time
import numpy as np
import pandas as pd
from numba import njit

# ---------------------------------------------------------------- constants
H, W, O = 0, 1, 2                      # activity types
HW_M, HO_M, NO_M = 0, 1, 2              # matrix ids
WORK_CODES = {"02", "66"}               # Office, Outside Sales
DROP_CODES = {"00", "55", "77"}         # stayed home / out of area markers
R_TOL = 0.05                            # r_m within [0.95, 1.05] counts as "approximately 1"
SEED = 42

FLAG_REASONS = {
    0: "assigned",
    1: "S1: no candidate work zone with non-zero HW flow (condition 1)",
    2: "S1: home zone HW total already met (condition 2)",
    3: "S1: every candidate work zone's HW total already met (condition 3)",
    4: "S1: no candidate cell with remaining HW room (Eq. 23 weights all zero)",
    7: "S2: no candidate zone for an OTHER or non-home WORK activity passes remaining-capacity + look-ahead checks",
    9: "dropped before assignment: chain contains code 00/55/77, or neither starts nor ends at HOME",
}


# ---------------------------------------------------------------- numba kernels
@njit(cache=True)
def _sample(weights, n):
    tot = 0.0
    for i in range(n):
        tot += weights[i]
    if tot <= 0.0:
        return -1
    u = np.random.random() * tot
    acc = 0.0
    for i in range(n):
        acc += weights[i]
        if u < acc and weights[i] > 0.0:
            return i
    for i in range(n - 1, -1, -1):          # floating-point guard
        if weights[i] > 0.0:
            return i
    return -1


@njit(cache=True)
def _kind(a, b):
    """Table 2 trip type: 0 HW, 1 HO, 2 NO, -1 not recorded (HOME->HOME)."""
    if a == H and b == H:
        return -1
    if (a == H and b == W) or (a == W and b == H):
        return 0
    if (a == H and b == O) or (a == O and b == H):
        return 1
    return 2


@njit(cache=True)
def local_search(st_off, st_type, wgrp, loc, flag, candmask, T3, Th3, use_kind,
                 max_pass, mem, tk, tz, td):
    """Local improvement after the constructive stages.
    A 'slot' is one OTHER activity or one WORK group (W-O-W members move together).
    For every slot of every assigned agent, try every zone q that keeps all of the
    slot's trips on candidate pairs (Eq. 9); move the slot to the zone that lowers
    sum_t sum_od (That - T)^2 the most. Passes repeat until no slot moves or
    max_pass is reached. All three trip types are counted (use_kind). Flagged agents are
    not touched."""
    na = st_off.size - 1
    nz = T3.shape[1]
    total = 0
    npass = 0
    for p in range(max_pass):
        npass = p + 1
        moved = 0
        for i in range(na):
            if flag[i] != 0:
                continue
            s0, s1 = st_off[i], st_off[i + 1]
            for s in range(s0, s1):
                t = st_type[s]
                if t == H or loc[s] < 0:
                    continue
                nm = 0
                if t == O:
                    mem[0] = s; nm = 1
                else:
                    g = wgrp[s]
                    first = True
                    for u in range(s0, s):
                        if st_type[u] == W and wgrp[u] == g:
                            first = False
                            break
                    if not first:
                        continue
                    for u in range(s, s1):
                        if st_type[u] == W and wgrp[u] == g:
                            mem[nm] = u; nm += 1
                # trips between the slot and the rest of the chain
                nt = 0
                for jm in range(nm):
                    u = mem[jm]
                    for side in range(2):
                        v = u - 1 if side == 0 else u + 1
                        if v < s0 or v >= s1:
                            continue
                        inside = False
                        for j2 in range(nm):
                            if mem[j2] == v:
                                inside = True
                        if inside:
                            continue
                        k = _kind(st_type[v], st_type[u]) if side == 0 else _kind(st_type[u], st_type[v])
                        if k < 0 or not use_kind[k] or loc[v] < 0:
                            continue
                        tk[nt] = k; tz[nt] = loc[v]; td[nt] = side; nt += 1
                if nt == 0:
                    continue
                cur = loc[s]
                rem = 0
                for j in range(nt):
                    if td[j] == 0:
                        o = tz[j]; d = cur
                    else:
                        o = cur; d = tz[j]
                    e = Th3[tk[j], o, d] - T3[tk[j], o, d]
                    rem += -2 * e + 1
                    Th3[tk[j], o, d] -= 1
                best = cur
                bestd = 0
                for q in range(nz):
                    ok = True
                    for j in range(nt):
                        if td[j] == 0:
                            if not candmask[tz[j], q]:
                                ok = False; break
                        else:
                            if not candmask[q, tz[j]]:
                                ok = False; break
                    if not ok:
                        continue
                    add = 0
                    for j in range(nt):
                        if td[j] == 0:
                            o = tz[j]; d = q
                        else:
                            o = q; d = tz[j]
                        e = Th3[tk[j], o, d] - T3[tk[j], o, d]
                        add += 2 * e + 1
                        Th3[tk[j], o, d] += 1
                    for j in range(nt):
                        if td[j] == 0:
                            Th3[tk[j], tz[j], q] -= 1
                        else:
                            Th3[tk[j], q, tz[j]] -= 1
                    if rem + add < bestd:
                        bestd = rem + add
                        best = q
                for j in range(nt):
                    if td[j] == 0:
                        Th3[tk[j], tz[j], best] += 1
                    else:
                        Th3[tk[j], best, tz[j]] += 1
                if best != cur:
                    for jm in range(nm):
                        loc[mem[jm]] = best
                    moved += 1
        total += moved
        if moved == 0:
            break
    return npass, total


@njit(cache=True)
def stage1(order, home, ep_off, ep_stop, ep_hw, ep_wh,
           cand_off, cand_idx, T, Th, rowT, colT, rowH, colH,
           loc, flag, seed, wbuf, ibuf, over_hw):
    """Stage 1: home-based work assignment (Section 2.4.1, Algorithm 1 lines 1-9)."""
    np.random.seed(seed)
    for oi in range(order.shape[0]):
        i = order[oi]
        h = home[i]
        e0, e1 = ep_off[i], ep_off[i + 1]
        done = 0
        reason = 0
        for e in range(e0, e1):
            c0, c1 = cand_off[h], cand_off[h + 1]
            n_od = 0
            n = 0
            # condition 2: home zone total already met
            cond2 = rowH[h] >= rowT[h]
            for j in range(c0, c1):
                if cond2:
                    break
                d = cand_idx[j]
                if T[h, d] <= 0:
                    continue
                n_od += 1
                if colH[d] >= colT[d]:          # condition 3
                    continue
                # Eq. (23) weight: smallest remaining room among the commute cells added
                # ((h,w) and (w,h) for HWH, (h,w) for HW-only, (w,h) for WH-only)
                r = T[h, d] - Th[h, d]
                if ep_hw[e] and ep_wh[e]:
                    r2 = T[d, h] - Th[d, h]
                    if r2 < r:
                        r = r2
                elif ep_wh[e]:
                    r = T[d, h] - Th[d, h]
                ibuf[n] = d
                wbuf[n] = r if r > 0 else 0.0
                n += 1
            w = -1
            if cond2:
                reason = 2
            elif n_od == 0:
                reason = 1
            elif n == 0:
                reason = 3
            else:
                k = _sample(wbuf, n)
                if k < 0:
                    reason = 4
                else:
                    w = ibuf[k]
            if w < 0:
                break                            # no eligible zone: flag (Section 2.4.1)
            s = ep_stop[e]
            loc[s] = w
            if ep_hw[e]:
                if Th[h, w] >= T[h, w]:
                    over_hw[0] += 1
                Th[h, w] += 1; rowH[h] += 1; colH[w] += 1
            if ep_wh[e]:
                if Th[w, h] >= T[w, h]:
                    over_hw[0] += 1
                Th[w, h] += 1; rowH[w] += 1; colH[h] += 1
            done += 1
        if reason != 0:
            # roll back this worker's earlier episodes, flag as non-traveler
            for e in range(e0 + done - 1, e0 - 1, -1):     # reverse order
                s = ep_stop[e]
                w = loc[s]
                if ep_wh[e]:
                    if Th[w, h] > T[w, h]:
                        over_hw[0] -= 1
                    Th[w, h] -= 1; rowH[w] -= 1; colH[h] -= 1
                if ep_hw[e]:
                    if Th[h, w] > T[h, w]:
                        over_hw[0] -= 1
                    Th[h, w] -= 1; rowH[h] -= 1; colH[w] -= 1
                loc[s] = -1
            flag[i] = reason


@njit(cache=True)
def _inc(M, Mh, a, b, sgn, cnt, candmask, is_no):
    """Add sgn to cell (a,b) of reconstructed matrix; keep NO look-ahead counts."""
    before = M[a, b] - Mh[a, b]
    Mh[a, b] += sgn
    after = M[a, b] - Mh[a, b]
    if is_no and candmask[a, b]:
        if before > 0 and after <= 0:
            cnt[a] -= 1
        elif before <= 0 and after > 0:
            cnt[a] += 1
    return before


@njit(cache=True)
def stage2(order, home, st_off, st_type, wgrp, ep_off, ep_stop, ep_hw, ep_wh,
           cand_off, cand_idx, candmask,
           THW, ThHW, rowH, colH, THO, ThHO, TNO, ThNO, cnt,
           loc, flag, seed, wbuf, ibuf, log_m, log_a, log_b, log_k,
           n_kind, over_kind):
    """Stage 2: joint HO/NO assignment (Section 2.4.2, Algorithm 1 lines 10-26).
    kinds: 0 H->O (sampled HO) 1 O->H (forced HO) 2 O->O (sampled NO)
           3 W->O (sampled NO) 4 O->W (forced NO) 5 W->W (forced NO)
           6 O->W (sampled NO) 7 W->W (sampled NO)
    WORK activities with no trip to or from HOME have no location after Stage 1;
    they are sampled here like OTHER activities (their trips are NO trips), and the
    sampled zone is shared by the other members of the same work group (W-O-W)."""
    np.random.seed(seed)
    for oi in range(order.shape[0]):
        i = order[oi]
        h = home[i]
        s0, s1 = st_off[i], st_off[i + 1]
        n = s1 - s0
        reason = 0
        nlog = 0
        # --- locations known before traversal: HOME (and WORK assigned in Stage 1)
        for s in range(s0, s1):
            if st_type[s] == H:
                loc[s] = h
        # --- chain begins at an OTHER activity (Section 2.4.2): its location is sampled
        #     from the home zone's candidates using the first trip:
        #     OTHER->HOME : in proportion to the remaining HO room in cell (o, h)
        #     otherwise   : at random among candidates that pass the look-ahead check
        if st_type[s0] == O:
            tn = st_type[s0 + 1]
            wn = loc[s0 + 1] if tn == W else -1
            c0, c1 = cand_off[h], cand_off[h + 1]
            m = 0
            for j in range(c0, c1):
                q = cand_idx[j]
                if tn == H:
                    r = THO[q, h] - ThHO[q, h]
                elif tn == W and wn >= 0:
                    r = 1 if TNO[q, wn] - ThNO[q, wn] > 0 else 0
                else:
                    r = 1 if cnt[q] > 0 else 0
                if r <= 0:
                    continue
                ibuf[m] = q
                wbuf[m] = r
                m += 1
            k = _sample(wbuf, m)
            if k >= 0:
                loc[s0] = ibuf[k]
            else:
                reason = 7
        # --- chronological traversal of trips
        if reason == 0:
            for s in range(s0 + 1, s1):
                ta = st_type[s - 1]
                tb = st_type[s]
                a = loc[s - 1]
                if tb == O or (tb == W and loc[s] < 0):
                    # destination is an unassigned OTHER activity, or a WORK activity with
                    # no trip to/from HOME: sample (Eq. 23). For WORK, ta is O or W -> NO.
                    is_no = ta != H
                    c0, c1 = cand_off[a], cand_off[a + 1]
                    has_next = s + 1 < s1
                    tn = st_type[s + 1] if has_next else -1
                    wn = loc[s + 1] if (has_next and tn == W) else -1
                    if tn == W and wn < 0:
                        tn = O          # next WORK not yet located: same check as O->O
                    m = 0
                    for j in range(c0, c1):
                        q = cand_idx[j]
                        r = (TNO[a, q] - ThNO[a, q]) if is_no else (THO[a, q] - ThHO[a, q])
                        if r <= 0:
                            continue
                        # look-ahead feasibility for the next trip
                        if tn == H:
                            if THO[q, h] - ThHO[q, h] <= 0:
                                continue
                        elif tn == O:
                            if cnt[q] <= 0:
                                continue
                        elif tn == W:
                            if TNO[q, wn] - ThNO[q, wn] <= 0:
                                continue
                        ibuf[m] = q
                        wbuf[m] = r
                        m += 1
                    k = _sample(wbuf, m)
                    if k < 0:
                        reason = 7                  # no candidate passes: flag (Section 2.4.2)
                        break
                    q = ibuf[k]
                    loc[s] = q
                    if tb == W:
                        kind = 6 if ta == O else 7
                        g = wgrp[s]
                        for p in range(s + 1, s1):          # W-O-W members share the zone
                            if wgrp[p] == g:
                                loc[p] = q
                    else:
                        kind = 2 if ta == O else (3 if ta == W else 0)
                    if is_no:
                        bef = _inc(TNO, ThNO, a, q, 1, cnt, candmask, True)
                        log_m[nlog] = NO_M
                    else:
                        bef = _inc(THO, ThHO, a, q, 1, cnt, candmask, False)
                        log_m[nlog] = HO_M
                    log_a[nlog] = a; log_b[nlog] = q; log_k[nlog] = kind
                    nlog += 1
                    n_kind[kind] += 1
                    if bef <= 0:
                        over_kind[kind] += 1
                else:
                    b = loc[s]
                    if ta == O and tb == H:
                        kind = 1
                        bef = _inc(THO, ThHO, a, b, 1, cnt, candmask, False)
                        log_m[nlog] = HO_M
                    elif ta == O and tb == W:
                        kind = 4
                        bef = _inc(TNO, ThNO, a, b, 1, cnt, candmask, True)
                        log_m[nlog] = NO_M
                    elif ta == W and tb == W:
                        kind = 5
                        bef = _inc(TNO, ThNO, a, b, 1, cnt, candmask, True)
                        log_m[nlog] = NO_M
                    else:
                        continue   # H->W, W->H recorded in Stage 1; H->H not in Table 2
                    log_a[nlog] = a; log_b[nlog] = b; log_k[nlog] = kind
                    nlog += 1
                    n_kind[kind] += 1
                    if bef <= 0:
                        over_kind[kind] += 1
        if reason != 0:
            # discard tentative HO/NO updates
            # undo in reverse order (LIFO); an increment had been beyond target iff
            # the room just before undoing it is <= -1
            for L in range(nlog - 1, -1, -1):
                kind = log_k[L]
                if log_m[L] == NO_M:
                    b4 = _inc(TNO, ThNO, log_a[L], log_b[L], -1, cnt, candmask, True)
                else:
                    b4 = _inc(THO, ThHO, log_a[L], log_b[L], -1, cnt, candmask, False)
                n_kind[kind] -= 1
                if b4 <= -1:
                    over_kind[kind] -= 1
            # subtract the agent's HW commute trips
            for e in range(ep_off[i], ep_off[i + 1]):
                w = loc[ep_stop[e]]
                if w < 0:
                    continue
                if ep_hw[e]:
                    ThHW[h, w] -= 1; rowH[h] -= 1; colH[w] -= 1
                if ep_wh[e]:
                    ThHW[w, h] -= 1; rowH[w] -= 1; colH[h] -= 1
            for s in range(s0, s1):
                loc[s] = -1
            flag[i] = reason



@njit(cache=True)
def work_groups(st_off, st_type):
    """Group WORK activities that share one work location.
    A WORK activity joins the previous WORK group only if it is in the same home-to-home
    tour and separated from it by OTHER activities only (e.g. W-O-W, a lunch break).
    Consecutive WORK activities (W-W) and WORK activities separated by HOME (W-H-W)
    start a new group and may get different work locations."""
    g = np.full(st_type.size, -1, np.int64)
    ng = 0
    for i in range(st_off.size - 1):
        last_g = -1          # group of the most recent WORK in this tour
        n_other = 0          # OTHER activities since that WORK
        for s in range(st_off[i], st_off[i + 1]):
            t = st_type[s]
            if t == H:
                last_g = -1; n_other = 0
            elif t == O:
                n_other += 1
            else:
                if last_g >= 0 and n_other > 0:
                    g[s] = last_g
                else:
                    g[s] = ng; last_g = ng; ng += 1
                n_other = 0
    return g, ng

# ---------------------------------------------------------------- helpers
def read_matrix(path, zone_ids):
    m = pd.read_csv(path, index_col=0)
    m.index = m.index.astype(int)
    m.columns = m.columns.astype(int)
    m = m.loc[zone_ids, zone_ids]
    return np.rint(m.values).astype(np.int64)      # paper: targets rounded to integers


def read_population(path):
    if path.lower().endswith(".pkl"):
        return pd.read_pickle(path)
    if path.lower().endswith(".rds"):
        import pyreadr
        return list(pyreadr.read_r(path).values())[0]
    return pd.read_csv(path)


def evaluate(name, T, Th, log):
    n = T.shape[0]
    rmse = np.sqrt(((Th - T) ** 2).sum() / n ** 2)                    # Eq. (26)
    rel = np.abs(Th - T).sum() / T.sum()                               # Eq. (27)
    over = np.clip(Th - T, 0, None).sum()
    under = np.clip(T - Th, 0, None).sum()
    log(f"  {name}: sum T={T.sum():,}  sum That={Th.sum():,}  RMSE={rmse:.4f}  "
        f"RelErr={rel:.4f}  over-target={over:,}  under-target={under:,}")
    row6 = dict(matrix=name, sum_T=int(T.sum()), sum_That=int(Th.sum()),
                RMSE=round(rmse, 4), rel_error_pct=round(100 * rel, 2),
                trips_over_target=int(over), trips_under_target=int(under))
    mask = T > 0
    tv, hv = T[mask].astype(float), Th[mask].astype(float)
    err = np.abs(hv - tv) / tv * 100
    bins = [(1, 5), (5, 10), (10, 50), (50, 100), (100, 500), (500, 1000), (1000, np.inf)]
    rows7 = []
    for lo, hi in bins:
        b = (tv >= lo) & (tv < hi)
        if b.sum() == 0:
            continue
        rows7.append(dict(matrix=name, bin=f"{lo}-{hi if hi != np.inf else '+'}",
                          n_cells=int(b.sum()), mean_err_pct=round(err[b].mean(), 2),
                          median_err_pct=round(float(np.median(err[b])), 2),
                          sum_T=int(tv[b].sum()), sum_That=int(hv[b].sum())))
    return row6, rows7


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--ls-passes", type=int, default=20,
                    help="maximum number of local-search passes (Section 2.4.3)")
    ap.add_argument("--dir", default=os.path.expanduser("~/Downloads"))
    ap.add_argument("--zones", default="zone_ids.csv")
    ap.add_argument("--cands", default="candidate_zones.csv")
    ap.add_argument("--hbw", default="HBW_matrix_calibrated.csv")
    ap.add_argument("--hbo", default="HBO_matrix_calibrated.csv")
    ap.add_argument("--nhb", default="NHB_matrix_calibrated.csv")
    ap.add_argument("--out", default="ala_out")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    P = lambda f: f if os.path.isabs(f) else os.path.join(args.dir, f)
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "run_log.txt"), "w")

    def log(s=""):
        print(s); logf.write(s + "\n"); logf.flush()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # ---- zones, targets, candidates
    zone_ids = pd.read_csv(P(args.zones)).iloc[:, 0].astype(int).values
    nz = len(zone_ids)
    z2i = {z: i for i, z in enumerate(zone_ids)}
    THW, THO, TNO = (read_matrix(P(f), zone_ids) for f in (args.hbw, args.hbo, args.nhb))
    cdf = pd.read_csv(P(args.cands))
    cdf = cdf[cdf.home_taz.isin(z2i) & cdf.candidate_zone.isin(z2i)]
    cdf = cdf.assign(o=cdf.home_taz.map(z2i), d=cdf.candidate_zone.map(z2i)).sort_values(["o", "d"])
    cand_off = np.zeros(nz + 1, np.int64)
    np.add.at(cand_off, cdf.o.values + 1, 1)
    cand_off = np.cumsum(cand_off)
    cand_idx = cdf.d.values.astype(np.int64)
    candmask = np.zeros((nz, nz), np.bool_)
    candmask[cdf.o.values, cdf.d.values] = True
    log(f"Zones: {nz}; zones with candidate lists: {(np.diff(cand_off) > 0).sum()}; "
        f"targets HW={THW.sum():,} HO={THO.sum():,} NO={TNO.sum():,}")

    # ---- population -> activity types per stop
    pop = read_population(args.pop)
    pop = pop[["person_id", "home_TAZ", "activity_chain"]].copy()
    pop["home_TAZ"] = pop.home_TAZ.astype(int)
    codes = pop.activity_chain.str.findall(r"\((\d{2})\)")
    bad = codes.apply(lambda c: any(x in DROP_CODES for x in c))
    # chain must be anchored at HOME: drop chains that neither start nor end at HOME
    no_anchor = codes.apply(lambda c: len(c) == 0 or (c[0] != "01" and c[-1] != "01"))
    drop = bad | no_anchor | ~pop.home_TAZ.isin(z2i)
    log(f"Population: {len(pop):,}; dropped {drop.sum():,} (00/55/77 code: {bad.sum():,}; "
        f"neither start nor end at HOME: {(no_anchor & ~bad).sum():,}; "
        f"home outside zones: {(~pop.home_TAZ.isin(z2i) & ~bad & ~no_anchor).sum():,})")
    dropped = pop[drop].copy()
    pop, codes = pop[~drop].reset_index(drop=True), codes[~drop].reset_index(drop=True)
    na = len(pop)
    to_type = lambda c: H if c == "01" else (W if c in WORK_CODES else O)
    types_list = [[to_type(c) for c in cc] for cc in codes]
    lens = np.array([len(t) for t in types_list], np.int64)
    st_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    st_type = np.fromiter((t for tl in types_list for t in tl), np.int64, st_off[-1])
    home = pop.home_TAZ.map(z2i).values.astype(np.int64)

    # ---- Stage 1 episodes: WORK stops adjacent to HOME
    prev_t = np.full(st_type.size, -1); next_t = np.full(st_type.size, -1)
    prev_t[1:] = st_type[:-1]; next_t[:-1] = st_type[1:]
    first = np.zeros(st_type.size, bool); first[st_off[:-1]] = True
    last = np.zeros(st_type.size, bool); last[st_off[1:] - 1] = True
    prev_t[first] = -1; next_t[last] = -1
    wgrp, ngrp = work_groups(st_off, st_type)
    wstops = np.nonzero(wgrp >= 0)[0]
    g_hw = np.zeros(ngrp, bool); g_wh = np.zeros(ngrp, bool)
    np.logical_or.at(g_hw, wgrp[wstops], prev_t[wstops] == H)
    np.logical_or.at(g_wh, wgrp[wstops], next_t[wstops] == H)
    g_rep = np.full(ngrp, -1, np.int64)
    g_rep[wgrp[wstops][::-1]] = wstops[::-1]          # first stop of each group
    ep_g = np.nonzero(g_hw | g_wh)[0]                  # groups with a commute trip
    ep_stop = g_rep[ep_g].astype(np.int64)
    order_ep = np.argsort(ep_stop, kind="stable")
    ep_g, ep_stop = ep_g[order_ep], ep_stop[order_ep]
    ep_hw = g_hw[ep_g]
    ep_wh = g_wh[ep_g]
    ep_agent = np.searchsorted(st_off, ep_stop, side="right") - 1
    ep_off = np.zeros(na + 1, np.int64)
    np.add.at(ep_off, ep_agent + 1, 1)
    ep_off = np.cumsum(ep_off)
    has_hw = np.zeros(na, bool); has_wh = np.zeros(na, bool)
    np.logical_or.at(has_hw, ep_agent, ep_hw); np.logical_or.at(has_wh, ep_agent, ep_wh)
    worker = has_hw | has_wh
    group = np.where(has_hw & has_wh, 0, np.where(has_hw, 1, 2))   # 0 HWH, 1 HW-only, 2 WH-only
    log(f"Agents assigned: {na:,}; workers (WORK next to HOME): {worker.sum():,} "
        f"(HWH {((group == 0) & worker).sum():,}, HW-only {((group == 1) & worker).sum():,}, "
        f"WH-only {((group == 2) & worker).sum():,}); work locations to sample: {ep_stop.size:,} "
        f"(workers with >1 work location possible: {(np.diff(ep_off) > 1).sum():,})")

    # ---- Stage 1 processing order (Eqs. 24-25, Algorithm 1 lines 1-5)
    Tm = THW.sum(axis=1)
    Nm = np.bincount(home[worker], minlength=nz)
    n_case = {">1": 0, "<1": 0, "~1": 0}
    r_zone = np.full(nz, np.nan)
    tier_of = np.zeros((nz, 3), np.int64)          # tier_of[m, g] = priority of group g in zone m
    for m in range(nz):
        if Nm[m] == 0:
            continue
        r = Tm[m] / (2 * Nm[m])
        r_zone[m] = r
        if r > 1 + R_TOL:
            gorder = [2, 0, 1]; n_case[">1"] += 1    # WH-only first
        elif r < 1 - R_TOL:
            gorder = [1, 0, 2]; n_case["<1"] += 1    # HW-only first
        else:
            gorder = [0, 1, 2]; n_case["~1"] += 1    # HWH first
        for t, g in enumerate(gorder):
            tier_of[m, g] = t
    # Algorithm 1 lines 4-5: workers ordered by the priority position of their group in
    # their home zone's list; within a position, workers from all zones in random order
    wk = np.nonzero(worker)[0]
    tier = tier_of[home[wk], group[wk]]
    order = wk[np.lexsort((rng.random(wk.size), tier))].astype(np.int64)
    log(f"Home zones by matching ratio: r>1: {n_case['>1']}, r<1: {n_case['<1']}, r~1: {n_case['~1']}")

    loc = np.full(st_type.size, -1, np.int64)
    flag = np.zeros(na, np.int64)
    ThHW = np.zeros_like(THW); ThHO = np.zeros_like(THO); ThNO = np.zeros_like(TNO)
    rowT, colT = THW.sum(1), THW.sum(0)
    rowH, colH = np.zeros(nz, np.int64), np.zeros(nz, np.int64)
    wbuf = np.zeros(nz, np.float64); ibuf = np.zeros(nz, np.int64)
    over_hw = np.zeros(1, np.int64)

    t1 = time.time()
    stage1(order, home, ep_off, ep_stop, ep_hw, ep_wh, cand_off, cand_idx,
           THW, ThHW, rowT, colT, rowH, colH, loc, flag, args.seed, wbuf, ibuf, over_hw)
    rep_loc = loc[g_rep]                                   # location of each group's first stop
    fill = (wgrp >= 0) & (loc < 0)
    loc[fill] = rep_loc[wgrp[fill]]                        # -1 stays -1 if group unassigned
    def run_ls(use_kind, label):
        """Local search on the current assignment; updates loc and the That matrices."""
        T3 = np.stack([THW, THO, TNO]); Th3 = np.stack([ThHW, ThHO, ThNO])
        sse0 = int(sum(((Th3[k] - T3[k]) ** 2).sum() for k in range(3) if use_kind[k]))
        mlen = int(lens.max()) + 1
        tl0 = time.time()
        npass, nmove = local_search(st_off, st_type, wgrp, loc, flag, candmask, T3, Th3,
                                    use_kind, args.ls_passes, np.zeros(mlen, np.int64),
                                    np.zeros(2 * mlen, np.int64), np.zeros(2 * mlen, np.int64),
                                    np.zeros(2 * mlen, np.int64))
        ThHW[:] = Th3[0]; ThHO[:] = Th3[1]; ThNO[:] = Th3[2]
        sse1 = int(sum(((Th3[k] - T3[k]) ** 2).sum() for k in range(3) if use_kind[k]))
        log(f"\nLocal search ({time.time() - tl0:.1f}s): {label}; passes {npass}, moves {nmove:,}; "
            f"objective {sse0:,} -> {sse1:,}")

    s1_flag = np.isin(np.arange(na), order) & (flag > 0)
    log(f"\nStage 1 ({time.time() - t1:.1f}s): workers assigned {(worker & (flag == 0)).sum():,}, "
        f"flagged {s1_flag.sum():,}; HW That={ThHW.sum():,}")
    for k in (1, 2, 3, 4):
        log(f"   {FLAG_REASONS[k]}: {(flag == k).sum():,}")

    # ---- Stage 2 order: agents with a work location first, random within group
    alive = flag == 0
    g1 = np.nonzero(alive & worker)[0]
    g2 = np.nonzero(alive & ~worker)[0]
    order2 = np.concatenate([rng.permutation(g1), rng.permutation(g2)]).astype(np.int64)

    cnt = (candmask & ((TNO - ThNO) > 0)).sum(axis=1).astype(np.int64)
    maxlen = int(lens.max())
    log_m = np.zeros(maxlen, np.int64); log_a = np.zeros(maxlen, np.int64)
    log_b = np.zeros(maxlen, np.int64); log_k = np.zeros(maxlen, np.int64)
    n_kind = np.zeros(8, np.int64); over_kind = np.zeros(8, np.int64)
    t2 = time.time()
    stage2(order2, home, st_off, st_type, wgrp, ep_off, ep_stop, ep_hw, ep_wh,
           cand_off, cand_idx, candmask, THW, ThHW, rowH, colH, THO, ThHO, TNO, ThNO, cnt,
           loc, flag, args.seed + 1, wbuf, ibuf, log_m, log_a, log_b, log_k, n_kind, over_kind)
    log(f"\nStage 2 ({time.time() - t2:.1f}s): agents completed {(flag == 0).sum():,}; "
        f"flagged in Stage 2 {(flag == 7).sum():,}")
    for k in (7,):
        log(f"   {FLAG_REASONS[k]}: {(flag == k).sum():,}")
    kinds = ["H->O (HO, sampled)", "O->H (HO, fixed ends)", "O->O (NO, sampled)",
             "W->O (NO, sampled)", "O->W (NO, fixed ends)", "W->W (NO, fixed ends)",
             "O->W (NO, sampled)", "W->W (NO, sampled)"]
    log("\nTrips recorded in Stage 2 and trips added to cells already at target:")
    for k in range(8):
        log(f"   {kinds[k]:24s} trips={n_kind[k]:>10,}  added beyond target={over_kind[k]:>8,}")
    log(f"   HW trips added beyond target by the end of Stage 1: {over_hw[0]:,}")
    if args.ls_passes > 0:
        run_ls(np.array([True, True, True]), "HW, HO, NO")

    # ---- outputs: per-agent locations and trips; rebuild matrices as a check
    taz = np.where(loc >= 0, zone_ids[np.clip(loc, 0, None)], -1)
    seq = [ "-".join(map(str, taz[st_off[i]:st_off[i + 1]])) if flag[i] == 0 else ""
            for i in range(na)]
    out = pd.DataFrame({"person_id": pop.person_id.values, "home_taz": pop.home_TAZ.values,
                        "activity_chain": pop.activity_chain.values,
                        "type_sequence": ["".join("HWO"[t] for t in tl) for tl in types_list],
                        "taz_sequence": seq, "flag_code": flag,
                        "flag_reason": [FLAG_REASONS[f] for f in flag]})
    out = pd.concat([out, pd.DataFrame({"person_id": dropped.person_id.values,
                                        "home_taz": dropped.home_TAZ.values,
                                        "activity_chain": dropped.activity_chain.values,
                                        "type_sequence": "", "taz_sequence": "",
                                        "flag_code": 9, "flag_reason": FLAG_REASONS[9]})])
    out.to_csv(os.path.join(args.out, "agent_assignment.csv"), index=False)

    ok = np.repeat(flag == 0, lens)
    agent_of = np.repeat(np.arange(na), lens)
    s = np.nonzero(ok & ~last)[0]
    ta, tb = st_type[s], st_type[s + 1]
    pair = {(H, W): "HW", (W, H): "HW", (H, O): "HO", (O, H): "HO",
            (O, O): "NO", (W, O): "NO", (O, W): "NO", (W, W): "NO", (H, H): "HH"}
    ttype = np.array([pair[(a, b)] for a, b in zip(ta, tb)])
    trips = pd.DataFrame({"person_id": pop.person_id.values[agent_of[s]],
                          "trip_num": s - st_off[agent_of[s]] + 1,
                          "origin_type": np.array(list("HWO"))[ta], "dest_type": np.array(list("HWO"))[tb],
                          "origin_taz": taz[s], "dest_taz": taz[s + 1], "trip_type": ttype})
    trips.to_csv(os.path.join(args.out, "trips.csv"), index=False)

    rec = {}
    for name, Th in (("HW", ThHW), ("HO", ThHO), ("NO", ThNO)):
        R = np.zeros((nz, nz), np.int64)
        tt = trips[trips.trip_type == name]
        np.add.at(R, (tt.origin_taz.map(z2i).values, tt.dest_taz.map(z2i).values), 1)
        rec[name] = bool((R == Th).all())
    log(f"\nCheck: matrices rebuilt from trips.csv equal running That: {rec}")
    log(f"H->H trips in completed chains (not in Table 2, not recorded): {(ttype == 'HH').sum():,}")

    # ---- Tables 6 and 7
    log("\nTable 6 (matrix level):")
    t6, t7 = [], []
    for name, T, Th in (("HW", THW, ThHW), ("HO", THO, ThHO), ("NO", TNO, ThNO)):
        r6, r7 = evaluate(name, T, Th, log)
        t6.append(r6); t7 += r7
    pd.DataFrame(t6).to_csv(os.path.join(args.out, "table6_matrix_level.csv"), index=False)
    t7 = pd.DataFrame(t7)
    t7.to_csv(os.path.join(args.out, "table7_volume_bins.csv"), index=False)
    log("\nTable 7 (by target cell volume):\n" + t7.to_string(index=False))

    # largest NO cells: diagonal or not
    big = np.argwhere(TNO >= 500)
    log("\nNO cells with target >= 500:")
    for a, b in big:
        log(f"   {zone_ids[a]}->{zone_ids[b]}  diagonal={a == b}  T={TNO[a, b]}  That={ThNO[a, b]}")
    log(f"\nTotal runtime {time.time() - t0:.1f}s")
    np.savez_compressed(os.path.join(args.out, "matrices.npz"), zone_ids=zone_ids,
                        THW=THW, THO=THO, TNO=TNO, ThHW=ThHW, ThHO=ThHO, ThNO=ThNO)


if __name__ == "__main__":
    main()
