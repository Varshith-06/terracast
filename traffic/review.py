"""
Experiments added for the COMSNETS 2027 MINDS reviews.

  routing     every forecaster of the model comparison run through the route planner, each
              with its own cross-year safety margin (reviewer 2: does the forecast's lead
              over simpler models carry through to routing?)
  vci         sensitivity of the vehicle cone indices, bands and daily GO / SLOW-GO / NO-GO
              calls to the assumed running gear and the game-file masses (reviewers 1, 2)
  vci_routing the route backtest of today's map against the forecast, redone under the
              largest of those changes
  wear        convoy results under other pass-wear curves than ln(n)/ln(50) (reviewer 1)
  nwp         Ridge given the observed rainfall of the coming days, as a perfect weather
              forecast would supply it: an upper bound on what NWP input adds (reviewer 1)

Usage:  python -m traffic.review [routing|vci|vci_routing|wear|nwp ...]   (all when none given)
Writes outputs/review/*.csv and prints the numbers quoted in the paper.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from traffic import forecast as F
from traffic import paths
from traffic import planner as PL
from traffic import terrain as T
from traffic import vehicles as V

OUT = paths.OUTPUTS / "review"

# forecasters of Table III that go through the planner (name in test_predictions.npz)
ROUTED = ["Persistence", "Climatology", "ARIMAX-Fourier (DHR)", "Ridge", "RandomForest",
          "LightGBM", "LSTM", "GRU", "TCN", "Transformer", "TFT", "N-BEATS", "Ensemble(top3)"]


def _test_forecasts():
    """All forecasters on the 2024-25 test origins: the model comparison plus the deployed
    GRU-Ridge, on the same origins and actual values."""
    fc = dict(np.load(paths.FORECASTER_OUT / "test_forecasts.npz", allow_pickle=False))
    mc = np.load(paths.FORECAST_OUT / "test_predictions.npz", allow_pickle=True)
    assert np.array_equal(mc["origins"], fc["origins"]), "rerun traffic.run: origins differ"
    assert np.allclose(mc["Y"], fc["actual"]), "rerun traffic.run: RCI target differs"
    preds = {k: np.asarray(mc[k], float) for k in ROUTED}
    preds["GRU-Ridge"] = fc["GRU_Ridge"]
    return fc, preds


# ------------------------------------------------------------------------ routing
def routing(horizons=(3, 7)):
    fc, preds = _test_forecasts()
    fleet = V.add_vci(V.load_vehicles())
    years = pd.to_datetime(fc["dates"]).year.values
    dec = F.decision_table(fc["actual"], preds, years, fleet)
    dec.to_csv(OUT / "decisions_all_models.csv", index=False)

    g = PL.Grid(T.load())
    reps = PL.representatives(fleet)
    st = json.load(open(PL.OUT / "setup.json"))
    sources, dests = np.array(st["sources"]), np.array(st["dests"])
    actual, dates = fc["actual"], pd.to_datetime(fc["dates"])
    cache, rows = {}, []

    def plan(band, rci):
        rep, key = reps[band], (band, round(float(rci) * 2) / 2)
        if key not in cache:
            mu = g.passability(rep["kind"], g.soil(key[1], rep["vci1"], rep["vci50"]))
            cache[key] = g.routes(mu, sources, dests)
        return cache[key]

    for i, day in enumerate(dates):
        for h in horizons:
            r_act = actual[i, h - 1]
            for band, rep in reps.items():
                mu_act = g.passability(rep["kind"], g.soil(r_act, rep["vci1"], rep["vci50"]))
                best = {od: (g.path_time(p, mu_act) if p is not None else np.inf)
                        for od, p in plan(band, r_act).items()}
                possible = int(np.isfinite(list(best.values())).sum())
                for name, P in preds.items():
                    m = PL._cross_year_margin(dec, name, band, h, day.year)
                    stuck = held = 0
                    for od, path in plan(band, P[i, h - 1] - m).items():
                        if path is None:
                            held += np.isfinite(best[od])
                        elif not np.isfinite(g.path_time(path, mu_act)):
                            stuck += 1
                    rows.append(dict(date=day, h=h, band=band, model=name, trips=len(best),
                                     possible=possible, stuck=stuck, held=held))
        if i % 120 == 0:
            print(f"  routing {day.date()}  maps cached {len(cache)}", flush=True)
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "routing_by_model.csv", index=False)
    s = bt.groupby(["h", "model"])[["trips", "possible", "stuck", "held"]].sum()
    s["stuck_pct"] = 100 * s.stuck / s.trips
    s["held_pct"] = 100 * s.held / s.possible
    s["sum_pct"] = s.stuck_pct + s.held_pct
    fp = (dec.assign(w=dec.vehicles * dec.false_alarms_per_year)
             .groupby(["rule", "h"]).apply(lambda d: d.w.sum() / d.vehicles.sum(), include_groups=False))
    print(s[["stuck_pct", "held_pct", "sum_pct"]].round(2).sort_values(["h", "sum_pct"]))
    print("pooled FP/yr at 3 and 7 days\n", fp.unstack()[[3, 7]].round(1))
    return s


# --------------------------------------------------------------------------- vci
def _vci_with(**kw):
    """Vehicle table with the assumed running gear / masses scaled. Keys: width, length,
    clear, wheels, tyre (scales tyre diameter and section width), mass, dcf."""
    saved = (V._TR_WIDTH, V._TR_LENGTH, V._TR_CLEAR, V._TR_WHEELS, V._TYRES, V.vci_wheeled)
    try:
        V._TR_WIDTH = V._TR_WIDTH * kw.get("width", 1.0)
        V._TR_LENGTH = V._TR_LENGTH * kw.get("length", 1.0)
        V._TR_CLEAR = V._TR_CLEAR * kw.get("clear", 1.0)
        V._TR_WHEELS = V._TR_WHEELS * kw.get("wheels", 1.0)
        t = kw.get("tyre", 1.0)
        V._TYRES = [(d * t, b * t, c) for d, b, c in saved[4]]
        if "dcf" in kw:
            f, dcf = saved[5], kw["dcf"]
            V.vci_wheeled = lambda mi, _d=1.0: f(mi, dcf)
        veh = V.load_vehicles()
        veh["mass_t"] = veh["mass_t"] * kw.get("mass", 1.0)
        return V.add_vci(veh)
    finally:
        V._TR_WIDTH, V._TR_LENGTH, V._TR_CLEAR, V._TR_WHEELS, V._TYRES, V.vci_wheeled = saved


def _classes(rci, v1, v50):
    """0 NO-GO, 1 SLOW-GO, 2 GO for each vehicle (rows) on each day (columns)."""
    r = rci[None, :]
    return np.where(r < v1[:, None], 0, np.where(r < v50[:, None], 1, 2))


VCI_CASES = [
    ("track width", "width"), ("track length", "length"), ("road wheels", "wheels"),
    ("ground clearance", "clear"), ("tire size", "tyre"), ("vehicle mass", "mass"),
]
# 15% tyre deflection is the assumed default; 10% (harder) and 25% (softer) bracket it
DCF = {"tire deflection 10%": (0.15 / 0.10) ** 0.25, "tire deflection 25%": (0.15 / 0.25) ** 0.25}


def _vci_cases():
    cases = [(f"{lab} {'+' if s > 0 else '-'}{abs(s):.0%}", {k: 1 + s})
             for lab, k in VCI_CASES for s in (-0.2, -0.1, 0.1, 0.2)]
    return cases + [(lab, {"dcf": d}) for lab, d in DCF.items()]


def vci_sensitivity():
    """Each assumption changed on its own. Changes are counted over the vehicles the
    assumption applies to: track sizes for tracked and half-tracks, tires for wheeled and
    half-tracks, mass for all."""
    fc = np.load(paths.FORECASTER_OUT / "test_forecasts.npz")
    rci = fc["actual"][:, 0]                                  # the test days' soil strength
    base = _vci_with()
    c0 = _classes(rci, base.vci1.values, base.vci50.values)
    med0 = base.groupby("band")[["vci1", "vci50"]].median()
    rows = []
    for lab, kw in _vci_cases():
        v = _vci_with(**kw)
        key = next(iter(kw))
        app = (base.type != "wheeled") if key in ("width", "length", "clear", "wheels") else               (base.type != "tracked") if key in ("tyre", "dcf") else np.ones(len(base), bool)
        app = np.asarray(app)
        d1 = (v.vci1.values - base.vci1.values)[app]
        c = _classes(rci, v.vci1.values, v.vci50.values)
        med = v.groupby("band")[["vci1", "vci50"]].median().reindex(med0.index)
        rows.append(dict(case=lab, vehicles=int(app.sum()),
                         vci1_median_abs=np.median(np.abs(d1)), vci1_max_abs=np.abs(d1).max(),
                         class_changed_pct=100 * (c != c0)[app].mean(),
                         nogo_changed_pct=100 * ((c == 0) != (c0 == 0))[app].mean(),
                         class_changed_fleet_pct=100 * (c != c0).mean(),
                         band_vci1_shift_max=float((med.vci1 - med0.vci1).abs().max())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "vci_sensitivity.csv", index=False)
    print(out.round(2).to_string(index=False))
    return out


ROUTING_CASES = ["track width -20%", "track width +20%", "track length -20%",
                 "track length +20%", "vehicle mass -10%", "vehicle mass +10%"]


def vci_routing(horizons=(3, 7)):
    """Route backtest of today's map against the forecast with its margin, with the band
    VCIs and margins recomputed under each changed assumption: does the comparison hold?"""
    fc = dict(np.load(paths.FORECASTER_OUT / "test_forecasts.npz", allow_pickle=False))
    years = pd.to_datetime(fc["dates"]).year.values
    preds = {"Persistence": fc["Persistence"], "GRU+Ridge": fc["GRU_Ridge"]}
    g = PL.Grid(T.load())
    st = json.load(open(PL.OUT / "setup.json"))
    sources, dests = np.array(st["sources"]), np.array(st["dests"])
    actual, dates = fc["actual"], pd.to_datetime(fc["dates"])
    anchor = fc["Persistence"][:, 0]
    cases = dict(_vci_cases())
    rows = []
    for lab in ["as assumed"] + ROUTING_CASES:
        fleet = _vci_with(**cases.get(lab, {}))
        reps = PL.representatives(fleet)
        dec = F.decision_table(actual, preds, years, fleet)
        cache = {}

        def plan(band, rci):
            rep, key = reps[band], (band, round(float(rci) * 2) / 2)
            if key not in cache:
                mu = g.passability(rep["kind"], g.soil(key[1], rep["vci1"], rep["vci50"]))
                cache[key] = g.routes(mu, sources, dests)
            return cache[key]

        for i, day in enumerate(dates):
            for h in horizons:
                r_act = actual[i, h - 1]
                for band, rep in reps.items():
                    mu_act = g.passability(rep["kind"], g.soil(r_act, rep["vci1"], rep["vci50"]))
                    best = {od: (g.path_time(p, mu_act) if p is not None else np.inf)
                            for od, p in plan(band, r_act).items()}
                    m = PL._cross_year_margin(dec, "GRU+Ridge", band, h, day.year)
                    for name, r in (("today", anchor[i]), ("forecast", fc["GRU_Ridge"][i, h - 1] - m)):
                        stuck = held = 0
                        for od, path in plan(band, r).items():
                            if path is None:
                                held += np.isfinite(best[od])
                            elif not np.isfinite(g.path_time(path, mu_act)):
                                stuck += 1
                        rows.append(dict(case=lab, h=h, band=band, planner=name, trips=len(best),
                                         possible=int(np.isfinite(list(best.values())).sum()),
                                         stuck=stuck, held=held))
        print(f"  {lab}: maps {len(cache)}", flush=True)
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "vci_routing.csv", index=False)
    s = bt.groupby(["case", "h", "planner"])[["trips", "possible", "stuck", "held"]].sum()
    s["stuck_pct"] = 100 * s.stuck / s.trips
    s["held_pct"] = 100 * s.held / s.possible
    s = s[["stuck_pct", "held_pct"]].unstack("planner")
    for k in ("stuck_pct", "held_pct"):
        s[(k, "fewer_pct")] = 100 * (1 - s[(k, "forecast")] / s[(k, "today")])
    print(s.round(2).to_string())
    return s


# -------------------------------------------------------------------------- wear
WEAR_CURVES = {
    "ln n (ours)": lambda n: np.log(n) / np.log(50.0),
    "sqrt n": lambda n: (np.sqrt(n) - 1) / (np.sqrt(50.0) - 1),
    "linear in n": lambda n: (n - 1) / 49.0,
}


def wear_sensitivity():
    g = PL.Grid(T.load())
    reps = PL.representatives(V.add_vci(V.load_vehicles()))
    fc = dict(np.load(paths.FORECASTER_OUT / "test_forecasts.npz", allow_pickle=False))
    st = json.load(open(PL.OUT / "setup.json"))
    keep = PL.wear_fraction
    res = []
    try:
        for name, f in WEAR_CURVES.items():
            PL.wear_fraction = f
            cv = PL.run_convoys(g, reps, fc, np.array(st["sources"]), np.array(st["dests"]))
            m = cv.groupby(["band", "mode"]).through.mean().unstack()
            for band, r in m.iterrows():
                res.append(dict(curve=name, band=band, follow=r["follow"], wear_aware=r["wear_aware"]))
            print(name, m.round(2).to_dict("index"), flush=True)
    finally:
        PL.wear_fraction = keep
    out = pd.DataFrame(res)
    out.to_csv(OUT / "wear_sensitivity.csv", index=False)
    print(out.round(2).to_string(index=False))
    return out


# --------------------------------------------------------------------------- nwp
def nwp_oracle():
    """Ridge on the RCI change, as in the deployed forecaster, with and without the
    observed rainfall of days t+1..t+h (its total, the last three days, the window of the
    rain factor in the RCI, and the total's log and products with today's RCI, as the same
    rain lowers dry soil far more than wet): what a perfect rainfall forecast would add."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from traffic import run as R
    ds = R.build_arrays()
    rain = ds["raw"]["rain"].values
    n = len(rain)

    def fut(ors, h):
        tot = np.array([rain[min(t + 1, n - 1): t + h + 1].sum() for t in ors])
        now = ds["y"][ors]
        cols = [tot] + [rain[np.minimum(ors + h - k, n - 1)] * (h - k >= 1) for k in range(3)]
        cols += [np.log1p(tot), np.log1p(tot) * now, tot * now, np.log1p(tot) * np.log(now)]
        return np.column_stack(cols)

    o_tr, o_va, o_te = ds["o_tr"], ds["o_va"], ds["o_te"]
    full = np.concatenate([o_tr, o_va])
    y_te = R.levels(ds, o_te)
    a_te = R.anchors(ds, o_te)
    rows = []
    for tag in ("Ridge", "Ridge + observed future rain"):
        for h in range(R.H):
            def X(ors):
                x = ds["Xtab"][ors]
                return np.hstack([x, fut(ors, h + 1)]) if tag != "Ridge" else x
            sc = StandardScaler().fit(X(o_tr))
            Dtr, Dva = R.deltas(ds, o_tr)[:, h], R.deltas(ds, o_va)[:, h]
            errs = {a: np.mean((Ridge(alpha=a).fit(sc.transform(X(o_tr)), Dtr)
                                .predict(sc.transform(X(o_va))) - Dva) ** 2)
                    for a in [0.1, 1, 10, 100, 1000, 10000]}
            a = min(errs, key=errs.get)
            sc2 = StandardScaler().fit(X(full))
            m = Ridge(alpha=a).fit(sc2.transform(X(full)), np.concatenate([Dtr, Dva]))
            p = m.predict(sc2.transform(X(o_te))) + a_te
            e = p - y_te[:, h]
            ss = np.sum((y_te[:, h] - y_te[:, h].mean()) ** 2)
            rows.append(dict(model=tag, h=h + 1, rmse=float(np.sqrt(np.mean(e ** 2))),
                             r2=float(1 - np.sum(e ** 2) / ss)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "nwp_oracle.csv", index=False)
    print(out.pivot(index="model", columns="h", values="rmse").round(2))
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = dict(routing=routing, vci=vci_sensitivity, vci_routing=vci_routing,
                wear=wear_sensitivity, nwp=nwp_oracle)
    for name in (sys.argv[1:] or list(jobs)):
        print(f"=== {name}", flush=True)
        jobs[name]()
