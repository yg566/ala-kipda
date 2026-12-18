"""
Benchmarks of Sections 3.2 and 3.3, implemented as described in the paper.

Table 5 (Section 3.2): on one benchmark instance, compare
    Prime problem (ALA)    Eqs. (7)-(13), solved with Gurobi
    Decomposition problem  HW subproblem Eqs. (14)-(17), then HO-NO subproblem
                           Eqs. (18)-(22), solved with Gurobi
    Proposed heuristic     Algorithm 1 (ala_heuristic.py)
    Random sampling
Figure 3 (Section 3.3): exact decomposition vs. heuristic on instances of increasing size.

Benchmark instance (Section 3.2): a random set of TAZs and a random sample of agents living
in them, drawn after the same chain cleaning as the full run (chains with codes 00/55/77 or
with no HOME at either end are removed). Every activity is located within the selected TAZs.

Solver settings (Section 3.2): Gurobi, up to 24 threads, relative optimality gap 1%,
time limit 1,800 s per solve.

Usage (Jupyter):
    %run ala_benchmark.py --pop synthetic_resampled.rds --dir . --task table5
    %run ala_benchmark.py --pop synthetic_resampled.rds --dir . --task figure3
"""
import argparse, os, re, sys, time, subprocess
import numpy as np
import pandas as pd

H, W, O = 0, 1, 2
WORK_CODES = {"02", "66"}
DROP_CODES = {"00", "55", "77"}
TYPES = ("HW", "HO", "NO")

MIP_GAP = 0.01         # relative optimality gap (Section 3.2)
TIME_LIMIT = 1800      # seconds per solve (Section 3.2)
THREADS = 24           # Section 3.2


# ----------------------------------------------------------------------------- data
def read_matrix(path, zone_ids):
    m = pd.read_csv(path, index_col=0)
    m.index = m.index.astype(int); m.columns = m.columns.astype(int)
    return np.rint(m.loc[zone_ids, zone_ids].values).astype(np.int64)


def read_population(path):
    if path.lower().endswith(".pkl"):
        return pd.read_pickle(path)
    if path.lower().endswith(".rds"):
        import pyreadr
        return list(pyreadr.read_r(path).values())[0]
    return pd.read_csv(path)


def load_inputs(a):
    P = lambda f: f if os.path.isabs(f) else os.path.join(a.dir, f)
    zone_ids = pd.read_csv(P(a.zones)).iloc[:, 0].astype(int).values
    T = {"HW": read_matrix(P(a.hbw), zone_ids), "HO": read_matrix(P(a.hbo), zone_ids),
         "NO": read_matrix(P(a.nhb), zone_ids)}
    cand = pd.read_csv(P(a.cands))
    pop = read_population(a.pop)[["person_id", "home_TAZ", "activity_chain"]].copy()
    pop["home_TAZ"] = pop.home_TAZ.astype(int)
    codes = pop.activity_chain.astype(str).str.findall(r"\((\d{2})\)")
    bad = codes.apply(lambda c: any(x in DROP_CODES for x in c))
    no_anchor = codes.apply(lambda c: len(c) == 0 or (c[0] != "01" and c[-1] != "01"))
    keep = ~bad & ~no_anchor & pop.home_TAZ.isin(set(zone_ids))
    pop = pop[keep].reset_index(drop=True)
    pop["types"] = [[H if c == "01" else (W if c in WORK_CODES else O) for c in cc]
                    for cc in codes[keep]]
    return zone_ids, T, cand, pop


def trip_type(a, b):
    """Trip type of the trip from activity type a to b (Eqs. 4-6 and Table 2):
    HOME<->WORK is HW, HOME<->OTHER is HO, every other trip is NO; HOME->HOME is not recorded."""
    if a == H and b == H:
        return None
    if (a == H and b == W) or (a == W and b == H):
        return "HW"
    if (a == H and b == O) or (a == O and b == H):
        return "HO"
    return "NO"


def work_groups(types):
    """Work activities in the same tour separated only by OTHER activities share one work
    location; WORK->WORK and WORK-HOME-WORK start a new location (Section 2.3.2)."""
    g = [-1] * len(types); ng = 0; last = -1; n_other = 0
    for s, t in enumerate(types):
        if t == H:
            last = -1; n_other = 0
        elif t == O:
            n_other += 1
        else:
            if last >= 0 and n_other > 0:
                g[s] = last
            else:
                g[s] = ng; last = ng; ng += 1
            n_other = 0
    return g


def round_to_total(M, total):
    """Largest-remainder rounding of a non-negative matrix to an integer total."""
    if M.sum() <= 0 or total <= 0:
        return np.zeros_like(M, dtype=np.int64)
    X = M / M.sum() * total
    F = np.floor(X).astype(np.int64)
    r = int(total - F.sum())
    if r > 0:
        idx = np.argsort(-(X - F), axis=None)[:r]
        F.flat[idx] += 1
    return F


def build_instance(zone_ids, T, cand, pop, n_taz, n_agents, seed):
    """Random TAZs, then a random sample of agents living in them. Targets are the full
    matrices restricted to the selected TAZs (candidate pairs only), rescaled per trip type
    to the number of trips implied by the sampled chains and rounded to integers."""
    rng = np.random.default_rng(seed)
    has_list = set(cand.home_taz.unique())
    residents = pop.home_TAZ.value_counts()
    pool = [z for z in zone_ids if z in has_list and residents.get(z, 0) > 0]
    Z = np.sort(rng.choice(pool, size=n_taz, replace=False))
    zi = {z: k for k, z in enumerate(Z)}
    full_idx = {z: k for k, z in enumerate(zone_ids)}
    sel = np.array([full_idx[z] for z in Z])

    elig = pop[pop.home_TAZ.isin(zi)]
    take = min(n_agents, len(elig))
    ag = elig.iloc[rng.choice(len(elig), size=take, replace=False)].reset_index(drop=True)

    c = cand[cand.home_taz.isin(zi) & cand.candidate_zone.isin(zi)]
    C = np.zeros((n_taz, n_taz), bool)
    C[c.home_taz.map(zi).values, c.candidate_zone.map(zi).values] = True

    n_trips = {t: 0 for t in TYPES}
    for tl in ag.types:
        for a, b in zip(tl[:-1], tl[1:]):
            tt = trip_type(a, b)
            if tt:
                n_trips[tt] += 1
    # cells that are not candidate pairs cannot receive trips (Eq. 9), so they are excluded
    Tsub = {t: round_to_total(T[t][np.ix_(sel, sel)].astype(float) * C, n_trips[t]) for t in TYPES}
    return {"Z": Z, "C": C, "agents": ag, "home": ag.home_TAZ.map(zi).values,
            "T": Tsub, "n_trips": n_trips, "seed": seed}


def objective(T, Th):
    """Eq. (7)."""
    return float(sum(((Th[t] - T[t]) ** 2).sum() for t in TYPES))


# ----------------------------------------------------------------------------- exact
def solve_exact(inst, which, fixed=None, verbose=False):
    """which = 'full': Prime problem, Eqs. (7)-(13), every WORK and OTHER activity.
               'hw'  : HW subproblem, Eqs. (14)-(17): work activities with a trip to or from
                       HOME, HW trips only.
               'hono': HO-NO subproblem, Eqs. (18)-(22): OTHER activities and work activities
                       without a trip to or from HOME, with the HW work locations fixed
                       (`fixed`); HO and NO trips.
    Variables x (Eq. 8) are binary location choices; HOME is fixed at the home zone.
    Eq. (9) forbids consecutive locations that are not candidate pairs. The product of two
    location variables (Eq. 10) is represented by a binary y with Eqs. (11)-(13)."""
    import gurobipy as gp
    from gurobipy import GRB
    n = len(inst["Z"]); C = inst["C"]; home = inst["home"]; T = inst["T"]
    use = {"full": TYPES, "hw": ("HW",), "hono": ("HO", "NO")}[which]

    m = gp.Model(f"ALA_{which}")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = TIME_LIMIT
    m.Params.MIPGap = MIP_GAP
    m.Params.Threads = THREADS

    expr = {t: [[gp.LinExpr() for _ in range(n)] for _ in range(n)] for t in use}
    xvars = {}

    for i, tl in enumerate(inst["agents"].types):
        h = int(home[i]); g = work_groups(tl)
        commute = {g[s] for s, t in enumerate(tl) if t == W and
                   ((s > 0 and tl[s - 1] == H) or (s + 1 < len(tl) and tl[s + 1] == H))}

        def key(s):
            return (i, "o", s) if tl[s] == O else (i, "w", g[s])

        def role(s):                       # 'fixed' zone, 'var', or None (not in this problem)
            t = tl[s]
            if t == H:
                return ("fixed", h)
            if which == "hw":
                return ("var", None) if (t == W and g[s] in commute) else (None, None)
            if which == "hono" and t == W and g[s] in commute:
                return ("fixed", fixed[key(s)])
            return ("var", None)

        roles = [role(s) for s in range(len(tl))]
        for s in range(len(tl)):                                  # Eq. (8)
            if roles[s][0] == "var" and key(s) not in xvars:
                xv = m.addVars(n, vtype=GRB.BINARY)
                m.addConstr(xv.sum() == 1)
                xvars[key(s)] = xv
        for s in range(1, len(tl)):
            ra, rb = roles[s - 1], roles[s]
            if ra[0] is None or rb[0] is None or (ra[0] == "fixed" and rb[0] == "fixed"):
                if ra[0] == "fixed" and rb[0] == "fixed":
                    tt = trip_type(tl[s - 1], tl[s])
                    if tt in use:
                        expr[tt][ra[1]][rb[1]] += 1
                continue
            tt = trip_type(tl[s - 1], tl[s])
            if ra[0] == "fixed":
                xb = xvars[key(s)]
                for d in range(n):
                    if not C[ra[1], d]:
                        m.addConstr(xb[d] == 0)                   # Eq. (9)
                    elif tt in use:
                        expr[tt][ra[1]][d] += xb[d]               # Eq. (10), x_o fixed at 1
            elif rb[0] == "fixed":
                xa = xvars[key(s - 1)]
                for o in range(n):
                    if not C[o, rb[1]]:
                        m.addConstr(xa[o] == 0)                   # Eq. (9)
                    elif tt in use:
                        expr[tt][o][rb[1]] += xa[o]               # Eq. (10), x_d fixed at 1
            else:
                xa, xb = xvars[key(s - 1)], xvars[key(s)]
                for o in range(n):
                    for d in range(n):
                        if not C[o, d]:
                            m.addConstr(xa[o] + xb[d] <= 1)       # Eq. (9)
                        elif tt in use:
                            y = m.addVar(vtype=GRB.BINARY)
                            m.addConstr(y <= xa[o])               # Eq. (11)
                            m.addConstr(y <= xb[d])               # Eq. (12)
                            m.addConstr(y >= xa[o] + xb[d] - 1)   # Eq. (13)
                            expr[tt][o][d] += y                   # Eq. (10)

    obj = gp.QuadExpr()
    for t in use:
        for o in range(n):
            for d in range(n):
                z = m.addVar(lb=0.0)
                m.addConstr(z == expr[t][o][d])                   # reconstructed flow
                obj += (z - T[t][o, d]) * (z - T[t][o, d])        # Eqs. (7), (14), (18)
    m.setObjective(obj, GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    rt = time.time() - t0
    out = {"which": which, "runtime": rt, "status": m.Status,
           "obj": m.ObjVal if m.SolCount else np.nan,
           "gap": m.MIPGap if m.SolCount else np.nan,
           "n_vars": m.NumVars, "n_constrs": m.NumConstrs, "loc": {}}
    if m.SolCount:
        for k, xv in xvars.items():
            out["loc"][k] = max(range(n), key=lambda z: xv[z].X)
    return out


def solve_decomposition(inst, verbose=False):
    """Section 2.3.2: HW subproblem, then the HO-NO subproblem with work locations fixed.
    Runtime and objective (Eq. 7) are the sums over the two subproblems."""
    hw = solve_exact(inst, "hw", verbose=verbose)
    ho = solve_exact(inst, "hono", fixed=hw["loc"], verbose=verbose)
    return {"runtime": hw["runtime"] + ho["runtime"], "obj": hw["obj"] + ho["obj"],
            "hw": hw, "hono": ho}


# ----------------------------------------------------------------------------- random
def random_sampling(inst, seed):
    """Each WORK and OTHER location is drawn uniformly at random among the zones that keep
    the trips to the previous activity and, when the next activity is HOME, to the next
    activity on candidate pairs (Eq. 9). Work activities that share a location (Section
    2.3.2) receive one draw."""
    rng = np.random.default_rng(seed)
    n = len(inst["Z"]); C = inst["C"]; T = inst["T"]
    Th = {t: np.zeros((n, n), np.int64) for t in TYPES}
    t0 = time.time()
    for i, tl in enumerate(inst["agents"].types):
        h = int(inst["home"][i]); g = work_groups(tl)
        loc = [None] * len(tl); gl = {}
        for s, t in enumerate(tl):
            if t == H:
                loc[s] = h
            elif t == W and g[s] in gl:
                loc[s] = gl[g[s]]
            else:
                ok = np.ones(n, bool)
                if s > 0:
                    ok &= C[loc[s - 1], :]
                if s + 1 < len(tl) and tl[s + 1] == H:
                    ok &= C[:, h]
                cands = np.nonzero(ok)[0]
                if cands.size == 0:
                    raise RuntimeError(f"agent {i}: no zone satisfies Eq. (9)")
                loc[s] = int(rng.choice(cands))
                if t == W:
                    gl[g[s]] = loc[s]
        for s in range(1, len(tl)):
            tt = trip_type(tl[s - 1], tl[s])
            if tt:
                Th[tt][loc[s - 1], loc[s]] += 1
    return {"runtime": time.time() - t0, "obj": objective(T, Th), "Th": Th}


# ----------------------------------------------------------------------------- heuristic
def run_heuristic(inst, heur_path, workdir, seed):
    """Writes the instance as input files and runs Algorithm 1 (ala_heuristic.py) on it."""
    os.makedirs(workdir, exist_ok=True)
    Z = inst["Z"]
    pd.DataFrame({"zone_id": Z}).to_csv(os.path.join(workdir, "zone_ids.csv"), index=False)
    o, d = np.nonzero(inst["C"])
    pd.DataFrame({"home_taz": Z[o], "candidate_zone": Z[d]}).to_csv(
        os.path.join(workdir, "candidate_zones.csv"), index=False)
    for t, f in zip(TYPES, ("HBW", "HBO", "NHB")):
        pd.DataFrame(inst["T"][t], index=Z, columns=Z).to_csv(
            os.path.join(workdir, f"{f}_matrix_calibrated.csv"))
    inst["agents"][["person_id", "home_TAZ", "activity_chain"]].to_csv(
        os.path.join(workdir, "pop.csv"), index=False)
    out = os.path.join(workdir, "out")
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, heur_path, "--pop", os.path.join(workdir, "pop.csv"),
           "--dir", workdir, "--out", out, "--seed", str(seed)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    log = open(os.path.join(out, "run_log.txt")).read()
    st = [float(x) for x in re.findall(r"(?:Stage [12]|Local search) \(([\d.]+)s\)", log)]
    M = np.load(os.path.join(out, "matrices.npz"))
    obj = float(sum(((M["Th" + t] - M["T" + t]) ** 2).sum() for t in TYPES))
    done = re.search(r"agents completed ([\d,]+)", log)
    return {"runtime": sum(st), "wall": wall, "obj": obj,
            "completed": int(done.group(1).replace(",", "")) if done else None}


# ----------------------------------------------------------------------------- tasks
def task_table5(a, data):
    inst = build_instance(*data, a.n_taz, a.n_agents, a.seed)
    print(f"Instance: {len(inst['Z'])} TAZs, {len(inst['agents']):,} agents, "
          f"mean chain length {inst['agents'].types.map(len).mean():.2f}, trips {inst['n_trips']}")
    full = solve_exact(inst, "full", verbose=a.verbose)
    print(f"Prime problem (ALA): obj {full['obj']:.0f}, {full['runtime']:.1f} s, "
          f"status {full['status']}, gap {full['gap']:.4f}")
    dec = solve_decomposition(inst, verbose=a.verbose)
    print(f"Decomposition: obj {dec['obj']:.0f}, {dec['runtime']:.1f} s, status "
          f"{dec['hw']['status']}/{dec['hono']['status']}, "
          f"gap {max(dec['hw']['gap'], dec['hono']['gap']):.4f}")
    run_heuristic(inst, a.heuristic, os.path.join(a.work, "table5"), a.seed)   # compile run
    heu = run_heuristic(inst, a.heuristic, os.path.join(a.work, "table5"), a.seed)
    print(f"Heuristic: obj {heu['obj']:.0f}, {heu['wall']:.2f} s, "
          f"completed {heu['completed']} of {len(inst['agents'])}")
    rnd = random_sampling(inst, a.seed)
    print(f"Random sampling: obj {rnd['obj']:.0f}, {rnd['runtime']:.2f} s")
    df = pd.DataFrame([
        ("Prime problem (ALA)", full["runtime"], full["obj"], full["gap"]),
        ("Decomposition problem", dec["runtime"], dec["obj"],
         max(dec["hw"]["gap"], dec["hono"]["gap"])),
        ("Proposed Heuristic", heu["wall"], heu["obj"], np.nan),
        ("Random Sampling", rnd["runtime"], rnd["obj"], np.nan),
    ], columns=["Method", "Runtime (s)", "Objective Value", "Gap"])
    df.to_csv(os.path.join(a.work, "table5.csv"), index=False)
    print(df.to_string(index=False))
    return df


def task_figure3(a, data):
    rows = []
    for nt, na in zip(a.fig_taz, a.fig_agents):
        inst = build_instance(*data, nt, na, a.seed)
        dec = solve_decomposition(inst, verbose=a.verbose)
        run_heuristic(inst, a.heuristic, os.path.join(a.work, f"fig3_{nt}"), a.seed)
        heu = run_heuristic(inst, a.heuristic, os.path.join(a.work, f"fig3_{nt}"), a.seed)
        st = max(dec["hw"]["status"], dec["hono"]["status"])
        gap = max(dec["hw"]["gap"], dec["hono"]["gap"])
        rows.append((nt, len(inst["agents"]), dec["runtime"], dec["obj"], st, gap,
                     heu["wall"], heu["obj"], heu["completed"]))
        print(f"{nt} TAZs, {len(inst['agents']):,} agents: exact {dec['obj']:.0f} in "
              f"{dec['runtime']:.1f} s (status {st}, gap {gap:.4f}); heuristic {heu['obj']:.0f} "
              f"in {heu['wall']:.2f} s")
    df = pd.DataFrame(rows, columns=["n_taz", "n_agents", "exact_runtime_s", "exact_obj",
                                     "exact_status", "exact_gap", "heuristic_runtime_s",
                                     "heuristic_obj", "heuristic_completed"])
    df.to_csv(os.path.join(a.work, "figure3.csv"), index=False)
    print(df.to_string(index=False))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--zones", default="zone_ids.csv")
    ap.add_argument("--cands", default="candidate_zones.csv")
    ap.add_argument("--hbw", default="HBW_matrix_calibrated.csv")
    ap.add_argument("--hbo", default="HBO_matrix_calibrated.csv")
    ap.add_argument("--nhb", default="NHB_matrix_calibrated.csv")
    ap.add_argument("--heuristic", default="ala_heuristic.py")
    ap.add_argument("--work", default="benchmark_out")
    ap.add_argument("--task", choices=["table5", "figure3", "both"], default="table5")
    ap.add_argument("--n-taz", type=int, default=8)
    ap.add_argument("--n-agents", type=int, default=200)
    ap.add_argument("--fig-taz", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    ap.add_argument("--fig-agents", type=int, nargs="+", default=[200, 250, 300, 350, 400])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    data = load_inputs(a)
    if a.task in ("table5", "both"):
        task_table5(a, data)
    if a.task in ("figure3", "both"):
        task_figure3(a, data)


if __name__ == "__main__":
    main()
