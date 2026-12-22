"""Command line: python -m alpha_lab.cli <command>"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from .config import SYMBOLS
from .db import Job, Strategy, make_session, now_ist


def _env():
    f = Path(__file__).parent.parent / ".env"
    if f.exists():
        from dotenv import load_dotenv
        load_dotenv(f)


def _columns(items):
    out = {}
    for x in items or []:
        if "=" not in x:
            raise ValueError(f"Write --col as ours=theirs, for example --col ts=Timestamp (got '{x}')")
        k, v = x.split("=", 1)
        out[k] = v
    return out


def _discover(S, symbol, options):
    from .research import Runner, create_job
    with S() as s:
        i = create_job(s, symbol, options).id
    print(f"Job {i}: searching {symbol}. This takes a minute or two.")
    out = Runner(S, i).run()
    for f in out["funnel"]:
        print(f"  {f['stage']:<34}{f['count']:>9,}")
    if out["synthetic"]:
        print("  This was SIMULATED data. It says nothing about real markets.")
    return i, out


def replay(S, strategy_id: int, start, end, demo=False) -> dict:
    """Run a strategy through stored bars as if live, one session at a time."""
    from .paper import engine
    with S() as s:
        st = engine.start(s, strategy_id, at=pd.Timestamp(start).to_pydatetime(), demo=demo)
        for day in pd.bdate_range(start, end):
            engine.process(s, st, (day + timedelta(hours=15, minutes=31)).to_pydatetime(), live=False)
            if st.status == "suspended":
                break
        return st.decay or {}


def live_loop(S, symbols, once=False):
    """Collect data and advance paper trading through the session."""
    from .data.kite import Collector, connect
    from .data.store import last_bar_ts
    from .paper.engine import tick
    col = Collector(connect(), S)
    need = sorted(set(symbols) | {"NIFTY", "BANKNIFTY"})
    print(f"Collecting {', '.join(need)}. Paper trading only. Ctrl+C to stop.")
    done = None
    while True:
        now = now_ist()
        slot = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
        mins = now.hour * 60 + now.minute
        if once or (now.weekday() < 5 and 9 * 60 + 15 <= mins <= 15 * 60 + 35):
            into = (now - slot).total_seconds()
            # Option quotes are taken just BEFORE a bar closes, so the signal at the close may use them.
            if once or into >= 275:
                for s in symbols:
                    _try(f"{s} options", lambda: col.snapshot_chain(s, now_ist()))
                    _try(f"{s} futures quote", lambda: col.quote_future(s, now_ist()))
                if not once:
                    time.sleep(max(0, 304 - (now_ist() - slot).total_seconds()))
                slot = slot + timedelta(minutes=5)
            if once or slot != done:
                # Entries happen at the open of the new bar, so the spread is sampled right now as well.
                for s in symbols:
                    _try(f"{s} futures quote", lambda: col.quote_future(s, now_ist()))
                for s in need:
                    # Kite can publish a finished bar a few seconds late, so ask again before giving up.
                    for attempt in range(1 if once else 4):
                        _try(f"{s} bars", lambda: col.collect_bars(s, now_ist(), 5 if done is None else 0))
                        with S() as db:
                            newest = last_bar_ts(db, s)
                        if newest and newest >= slot - timedelta(minutes=5) or slot.hour * 60 + slot.minute <= 9 * 60 + 15:
                            break
                        time.sleep(6)
                print(f"{now_ist():%H:%M:%S} paper: {tick(S)}")
                done = slot
        if once:
            return
        time.sleep(3)


def print_failures(S, job_id=None, every=False):
    from sqlalchemy import func, select
    from .db import Hypothesis
    from .validation.failure import job_report
    with S() as s:
        job_id = job_id or s.scalar(select(func.max(Job.id)).where(Job.status == "done"))
        job = s.get(Job, job_id) if job_id else None
        if job is None:
            sys.exit("No finished job found.")
        hs = [{"id": h.id, "title": h.title, "engine": h.engine, "status": h.status, "failed_gate": h.failed_gate,
               "evidence": h.evidence, "discovery": h.discovery, "spec": h.spec}
              for h in s.scalars(select(Hypothesis).where(Hypothesis.job_id == job_id).order_by(Hypothesis.id))]
    r = job_report(hs, job.config, (job.summary or {}).get("cost_bps"), job.summary)
    m = r["summary"]
    print(f"Job {job_id}, {job.symbol}\n{m['headline']}\n")
    cov = (job.summary or {}).get("coverage")
    if cov:
        print("What was searched (discovery period; t-statistics use days as clusters)")
        print(f"  {'Side':<6}{'Hold':>6}{'Tested':>9}{'Hold-only':>11}{'Best before':>13}{'Real':>6}{'Clear cost':>12}{'Shortlisted':>13}")
        for c in cov:
            print(f"  {c['direction']:<6}{c['minutes']:>4}m {c['tested']:>9,}{c['baseline_bps']:>+9.1f}bp{c['best_gross_bps']:>+11.1f}bp"
                  f"{c['real_before_costs']:>6}{c['clear_costs']:>12}{c['shortlisted']:>13}")
        print("  Hold-only: simply holding in that direction. Real: beats holding, before costs, after counting every attempt.\n"
              "  Clear cost: t above 1.645 after costs.\n")
    print("Main cause")
    for k, n in m["by_cause"].items():
        print(f"  {k:<40}{n:>4}")
    print("\nHow sure")
    for k, n in m["by_verdict"].items():
        print(f"  {k:<40}{n:>4}")
    print("\nFlags (a candidate can have several)")
    for label, key in (("Fewer trades than the minimum", "too_few_trades"), ("Unstable from period to period", "unstable"),
                       ("Before-cost profit from one regime", "regime_concentrated"), ("Profitable before costs only", "profitable_before_costs_only"),
                       ("  ...and significant before costs", "real_before_costs_only"), ("Mostly market drift", "mostly_drift"),
                       ("Too little data to detect a cost-sized edge", "underpowered")):
        print(f"  {label:<40}{m[key]:>4}")
    fx = lambda x, d=1: "  n/a" if x is None else f"{x:+.{d}f}"
    prior = (job.summary or {}).get("prior_runs") or []
    if prior:
        print("\nThis data was searched before")
        for p in prior:
            ch = "; ".join(f"{k} {v[0]} -> {v[1]}" for k, v in p["changed"].items()) or "same settings"
            print(f"  Job {p['job']}: {ch}")
        print("  Every re-search counts. Ideas already tested on the holdout cannot pass on it again.")
    print("\nGross and net, judged separately on fresh data")
    for k, n in m["by_edge"].items():
        print(f"  {k:<44}{n:>4}")
    if m["inconclusive"]:
        print("\nWhy the inconclusive ones are inconclusive (main reason; a candidate can have several)")
        for k, n in m["inconclusive"].items():
            print(f"  {k:<44}{n:>4}   (all flags: {m['inconclusive_flags'].get(k, n)})")
    if m["families"]:
        print(f"\nFamily-level validation: {len(m['families'])} independent ideas, each judged by its lead")
        print(f"  {'Fam':>3} {'Lead':>5} {'Vars':>5} {'Overlap':>8} {'Trades':>7} {'Gross':>7} {'Net':>7} {'Net 90% range':>16} {'FDR':>6}  Verdict")
        for f in m["families"]:
            v, L = f["lead"]["validation"] or {}, f["lead"]
            iv = v.get("interval") or {}
            rng = f"{fx(iv.get('low'))} to {fx(iv.get('high'))}" if iv.get("low") is not None else "n/a"
            ov = "" if f["max_overlap"] is None else f"{f['max_overlap']:.0%}"
            q = "" if L.get("q") is None else f"{L['q']:.2f}"
            print(f"  {f['family']:>3} #{f['lead_id']:<4} {f['variants']:>5} {ov:>8} {v.get('trades') or 0:>7} {fx(v.get('gross')):>7} {fx(v.get('net')):>7} "
                  f"{rng:>16} {q:>6}  {(L.get('edge') or {}).get('label', '')}")
        print("  Vars: variants grouped with the lead. Overlap: most shared entries between the lead and a variant.\n"
              "  FDR: false-discovery rate across families; only leads are tested.")
    if every:
        f = lambda x, d=1: "n/a" if x is None else f"{x:+.{d}f}"
        print()
        for d in r["items"]:
            if not d["failed"]:
                continue
            c, s_ = d["costs"], d["sample"]
            dr = d["drift"]
            inc = d.get("inconclusive")
            print(f"#{d['id']} {d['title']}\n   {d['cause_label']} (failed: {d['failed_gate_name']}). {d['verdict']['label']}. "
                  f"Before costs {f(c['gross'])} bps (holding alone {f(dr['baseline'])}), after {f(c['net'])}; {s_['trades']} trades"
                  + (f", would need about {s_['trades_needed']:,} ({s_['sessions_needed']:,} sessions)" if s_["trades_needed"] and s_["sessions_needed"] and s_["trades_needed"] > s_["trades"] else "")
                  + (f"; smallest detectable edge {s_['mde']:.1f} bps" if s_["mde"] else "") + "."
                  + (f"\n   Edge: {d['edge']['label']}." if d.get("edge") else "")
                  + (f" Inconclusive: {'; '.join(r['label'].lower() for r in inc['reasons'])}." if inc else ""))


def _try(what, fn):
    try:
        fn()
    except Exception as e:           # a failed fetch leaves data stale, and stale data means HOLD
        print(f"{now_ist():%H:%M:%S} {what} failed: {type(e).__name__}: {e}", file=sys.stderr)


def main(argv=None):
    _env()
    p = argparse.ArgumentParser(prog="alpha_lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="what is stored")
    sub.add_parser("features", help="list feature names")
    x = sub.add_parser("import-bars", help="futures or spot history: CSV, Parquet, zip or folder")
    x.add_argument("path"), x.add_argument("--symbol", required=True, choices=SYMBOLS)
    x.add_argument("--kind", default="FUT", choices=["FUT", "SPOT", "FUT1", "SPT1"],
                   help="FUT/SPOT: 5-minute bars; FUT1/SPT1: 1-minute bars (for 3-minute research)")
    x.add_argument("--cumulative-volume", action="store_true", help="volume is the day's running total")
    y = sub.add_parser("import-options", help="option quotes: CSV, Parquet, zip or folder")
    y.add_argument("path"), y.add_argument("--symbol", required=True, choices=SYMBOLS)
    y.add_argument("--every", default="5min")
    ob = sub.add_parser("import-option-bars", help="1-minute option OHLC (GFDL or similar), nearest expiry near the money")
    ob.add_argument("path"), ob.add_argument("--symbol", required=True, choices=SYMBOLS)
    ob.add_argument("--width", type=float, default=.03, help="strikes within this share of the forward (default 3%%)")
    bc = sub.add_parser("import-bhavcopy", help="end-of-day index option prices from NSE F&O bhavcopy files (old or UDiFF)")
    bc.add_argument("path"), bc.add_argument("--symbol", required=True, choices=SYMBOLS)
    bc.add_argument("--until", help="last date to import, e.g. 2025-03-31")
    for q in (x, y):
        q.add_argument("--col", action="append", metavar="OURS=THEIRS")
        q.add_argument("--dayfirst", action="store_true", help="dates are DD-MM-YYYY")
    c = sub.add_parser("collect", help="fetch recent futures and spot bars from Kite")
    c.add_argument("--days", type=int, default=60), c.add_argument("--symbols", nargs="+", default=list(SYMBOLS), choices=SYMBOLS)
    fy = sub.add_parser("fyers-history", help="back-fill 5-minute index, futures and (optionally) option history from FYERS")
    fy.add_argument("--symbols", nargs="+", default=["NIFTY", "BANKNIFTY"], choices=SYMBOLS)
    fy.add_argument("--from", dest="start", help="first date (default: two years ago)")
    fy.add_argument("--to", dest="end", help="last date (default: yesterday)")
    fy.add_argument("--options", action="store_true", help="also near-the-money option candles with IV (needs FYERS Prime)")
    fy.add_argument("--strikes", type=int, default=10, help="strikes either side of the index range (with --options)")
    fy.add_argument("--minute", action="store_true", help="1-minute index and futures bars (FUT1/SPT1) for 3-minute research")
    sub.add_parser("fyers-login", help="sign in to FYERS and save today's access token")
    sub.add_parser("kite-login", help="sign in to Kite and save today's access token")
    v = sub.add_parser("live", help="collect and paper trade through the session")
    v.add_argument("--symbols", nargs="+", default=["NIFTY", "BANKNIFTY"], choices=SYMBOLS), v.add_argument("--once", action="store_true")
    d = sub.add_parser("discover", help="run a discovery job now")
    d.add_argument("--symbol", default="BANKNIFTY", choices=SYMBOLS), d.add_argument("--options", default="{}", help="JSON settings")
    r = sub.add_parser("run-job")
    r.add_argument("id", type=int)
    m = sub.add_parser("demo", help="simulated market, discovery and paper replay")
    m.add_argument("--edge", type=float, default=35.0, help="planted effect in bps; 0 for pure noise")
    m.add_argument("--seed", type=int, default=1)
    ob = sub.add_parser("observe", help="keep a failed hypothesis as a research observation, or review them")
    ob.add_argument("action", choices=["add", "list"])
    ob.add_argument("hypothesis", type=int, nargs="?", help="hypothesis number (for add)")
    ob.add_argument("--note", default="")
    co = sub.add_parser("costs", help="what a round trip costs, item by item")
    co.add_argument("--symbol", default="BANKNIFTY", choices=SYMBOLS)
    co.add_argument("--hypothesis", type=int, help="also show the spread at this hypothesis's trade times")
    dg = sub.add_parser("diagnose", help="investigate why a job's candidates failed (never opens the holdout)")
    dg.add_argument("--job", type=int, help="job number (default: the latest finished job)")
    rg = sub.add_parser("registered", help="hypotheses written down in advance: list, register, run")
    rg.add_argument("action", choices=["list", "register", "run", "diagnose", "benchmark"])
    rg.add_argument("key", nargs="?", help="hypothesis to register (see: registered list), or 'all'")
    rg.add_argument("--symbol", default="BANKNIFTY", choices=SYMBOLS)
    rg.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                    help="register with changed settings, e.g. --set angle=45. A new registration; it counts in the correction for good")
    rg.add_argument("--note", default="", help="why the settings differ, kept with the registration")
    fa = sub.add_parser("failures", help="why a job's hypotheses failed")
    fa.add_argument("--job", type=int, help="job number (default: the latest finished job)")
    fa.add_argument("--all", action="store_true", help="list every candidate, not only the summary")
    sub.add_parser("purge-synthetic", help="delete all simulated data and strategies found in it")
    w = sub.add_parser("serve", help="start the API")
    w.add_argument("--port", type=int, default=5002), w.add_argument("--host", default="127.0.0.1")
    a = p.parse_args(argv)
    S = make_session()

    if a.cmd == "status":
        from .data.store import coverage
        with S() as s:
            rows = coverage(s)
        print("Nothing stored yet." if not rows else "\n".join(
            f"{r['symbol']:<10} {r['kind']:<8} {r['rows']:>10,}  {r['from']:%d %b %Y} to {r['to']:%d %b %Y %H:%M}{'  SIMULATED' if r['synthetic'] else ''}" for r in rows))
    elif a.cmd == "features":
        from .data.store import load_dataset
        from .data import synthetic
        import tempfile
        from .features.engine import MODULES, compute, module_of
        with tempfile.TemporaryDirectory() as t:
            T = make_session(f"sqlite:///{t}/f.db")
            with T() as s:
                synthetic.store(s, sessions=30)
                names = compute(load_dataset(s, "BANKNIFTY", "NIFTY")).columns
            T.kw["bind"].dispose()
        for k, label in MODULES.items():
            print(f"\n{label}\n  " + "\n  ".join(n for n in names if module_of(n) == k))
    elif a.cmd == "import-bars":
        from .data.importer import import_bars
        with S() as s:
            print(json.dumps(import_bars(s, a.path, a.symbol, a.kind, _columns(a.col), a.dayfirst, a.cumulative_volume), indent=2))
    elif a.cmd == "import-options":
        from .data.importer import import_options
        with S() as s:
            print(json.dumps(import_options(s, a.path, a.symbol, _columns(a.col), a.dayfirst, a.every), indent=2))
    elif a.cmd == "collect":
        from .data.kite import Collector, connect
        col = Collector(connect(), S)
        for sym in a.symbols:
            print(sym, json.dumps(col.collect_bars(sym, now_ist(), a.days)))
    elif a.cmd == "kite-login":
        from .data.kite import login
        f = Path(__file__).parent.parent / ".env"
        f.touch(mode=0o600, exist_ok=True)
        login(f)
    elif a.cmd == "fyers-login":
        from .data.fyers import login
        f = Path(__file__).parent.parent / ".env"
        f.touch(mode=0o600, exist_ok=True)
        login(f)
    elif a.cmd == "fyers-history":
        from datetime import date
        from .data.fyers import Backfill, QuotaReached, connect
        end = date.fromisoformat(a.end) if a.end else date.today() - timedelta(days=1)
        start = date.fromisoformat(a.start) if a.start else end - timedelta(days=730)
        bf = Backfill(connect(), S, minute=a.minute)
        for sym in a.symbols:
            try:
                print(sym, json.dumps(bf.run(sym, start, end, a.options, a.strikes)))
            except QuotaReached as e:
                sys.exit(f"{e}\nEverything fetched so far is saved. Run the same command tomorrow to carry on from here.")
            except ValueError as e:
                print(f"{sym}: stopped. {e}", file=sys.stderr)
    elif a.cmd == "live":
        live_loop(S, a.symbols, a.once)
    elif a.cmd == "discover":
        _discover(S, a.symbol, json.loads(a.options))
    elif a.cmd == "run-job":
        from .research import Runner
        Runner(S, a.id).run()
    elif a.cmd == "demo":
        from sqlalchemy import select, func
        from .data import synthetic
        from .db import Bar
        with S() as s:
            if s.scalar(select(func.count()).select_from(Bar).where(Bar.source != "synthetic")):
                sys.exit("This database holds real data. Point DATABASE_URL at an empty database for the demo.")
            print("Building 660 simulated sessions. Takes a minute or two.")
            synthetic.store(s, sessions=660, seed=a.seed, edge_bps=a.edge)
        cut = pd.bdate_range(end="2026-12-18", periods=60)
        job, _ = _discover(S, "BANKNIFTY", {"end": str((cut[0] - pd.Timedelta(days=1)).date())})
        with S() as s:
            ids = list(s.scalars(select(Strategy.id).where(Strategy.status == "approved")))
        for i in ids:
            d = replay(S, i, cut[0], cut[-1], demo=True)
            print(f"  Replayed strategy {i} on the 60 sessions after discovery: {d.get('trades', 0)} trades, "
                  f"{d.get('live') or 0:+.1f} bps each (validated {d.get('expected') or 0:+.1f}), {d.get('status', 'no trades')}")
    elif a.cmd == "observe":
        from .db import Observation
        from .observations import keep, review
        with S() as s:
            if a.action == "add":
                if not a.hypothesis:
                    sys.exit("Give the hypothesis number: observe add 40")
                o = keep(s, a.hypothesis, a.note)
                print(f"Kept hypothesis {a.hypothesis} as observation {o.id}. Its rule is frozen; it will only be checked on data it has not seen.")
            else:
                obs = list(s.scalars(select(Observation).order_by(Observation.id)))
                if not obs:
                    print("No observations kept yet. Keep one with: observe add <hypothesis number>")
                for o in obs:
                    r = review(s, o)
                    print(f"\nObservation {r['id']} (hypothesis {r['hypothesis_id']}, {r['symbol']}): {r['title']}" + (f"\n  Note: {r['note']}" if r["note"] else ""))
                    for c in r["checks"]:
                        if not c.get("trades"):
                            print(f"  {c['kind']}, {c['symbol']}: no trades yet" + (f" ({c['error']})" if c.get("error") else "."))
                            continue
                        iv = c["interval"]
                        print(f"  {c['kind']}, {c['symbol']}, {c['from']} to {c['to']}: {c['trades']} trades, before costs {c['gross']:+.1f} bps, "
                              f"after {c['net']:+.1f} (90% range {iv['low']:+.1f} to {iv['high']:+.1f}), t {c['t']:.1f}")
    elif a.cmd == "costs":
        from .cost_report import format_report, report
        with S() as s:
            print(format_report(report(s, a.symbol, hypothesis_id=a.hypothesis)))
    elif a.cmd == "import-option-bars":
        from .data.importer import import_option_bars
        with S() as s:
            print(json.dumps(import_option_bars(s, a.path, a.symbol, a.width), indent=2))
    elif a.cmd == "import-bhavcopy":
        from .data.importer import import_bhavcopy
        with S() as s:
            print(json.dumps(import_bhavcopy(s, a.path, a.symbol, a.until), indent=2))
    elif a.cmd == "registered":
        from . import prereg
        with S() as s:
            if a.action == "list":
                d = prereg.listing(s)
                print("Hypotheses that can be registered:")
                for c in d["catalog"]:
                    print(f"  {c['key']:<14} {c['title']} ({c['data']}). {c['reason']}\n  {'':<14} Settings: {c['params']}")
                print("\nRegistered:" if d["registrations"] else "\nNothing registered yet.")
                for r in d["registrations"]:
                    print(f"  {r['id']:>3} {r['symbol']:<10} {r['key']:<14} {r['registered_at'][:10]}  {r['result'].get('status', 'not run yet')}")
            elif a.action == "register":
                keys = list(prereg.CATALOG) if a.key == "all" else [a.key]
                if not a.key:
                    sys.exit("Name a hypothesis, or 'all': registered register daily_trend --symbol NIFTY")
                changes = {}
                for item in a.set:
                    name, _, value = item.partition("=")
                    try:
                        changes[name] = json.loads(value)
                    except ValueError:
                        changes[name] = value
                if changes and a.key == "all":
                    sys.exit("Change settings for one hypothesis at a time.")
                for k in keys:
                    unknown = set(changes) - set(prereg.CATALOG[k].params)
                    if unknown:
                        sys.exit(f"{k} has no setting {', '.join(sorted(unknown))}. Its settings: {', '.join(prereg.CATALOG[k].params)}")
                    r = prereg.register(s, a.symbol, k, changes or None, note=a.note)
                    print(f"Registered {k} for {a.symbol} on {r.registered_at:%Y-%m-%d} with settings {r.params}. "
                          f"Development {r.periods['development'][0]} to {r.periods['development'][1]}, holdout {r.periods['holdout'][0]} to "
                          f"{r.periods['holdout'][1]}, forward from {r.periods['forward_from']}. These are now fixed.")
            elif a.action == "benchmark":
                print(prereg.format_benchmark(prereg.spread_benchmark(s, a.symbol, a.key or "put_spread_weekly")))
            elif a.action == "diagnose":
                print(prereg.format_diagnostics(prereg.condor_diagnostics(s, a.symbol, key=a.key or "premium_sell")))
            else:
                print(prereg.format_report(prereg.run(s, a.symbol)))
    elif a.cmd == "diagnose":
        from sqlalchemy import func
        from .diagnosis import format_report, run
        with S() as s:
            jid = a.job or s.scalar(select(func.max(Job.id)).where(Job.status == "done"))
            if not jid:
                sys.exit("No finished job found.")
            print(f"Diagnosing job {jid}. Rebuilding its trades takes a minute or two.")
            d = run(s, jid)
            job = s.get(Job, jid)
            job.summary = {**(job.summary or {}), "diagnosis": d}
            s.commit()
        print(format_report(d))
    elif a.cmd == "failures":
        print_failures(S, a.job, a.all)
    elif a.cmd == "purge-synthetic":
        from sqlalchemy import delete
        from .data.store import delete_synthetic
        from .db import Decision, HoldoutLook, Hypothesis, Observation, PaperPosition, Pattern
        with S() as s:
            jobs = [j.id for j in s.scalars(select(Job)) if (j.summary or {}).get("synthetic") or j.status == "failed"]
            strat = select(Strategy.id).where(Strategy.synthetic)
            for M, cond in ((PaperPosition, PaperPosition.strategy_id.in_(strat)), (Decision, Decision.strategy_id.in_(strat)),
                            (Strategy, Strategy.synthetic),
                            (Observation, Observation.hypothesis_id.in_(select(Hypothesis.id).where(Hypothesis.job_id.in_(jobs)))),
                            (Hypothesis, Hypothesis.job_id.in_(jobs)), (Pattern, Pattern.job_id.in_(jobs)),
                            (HoldoutLook, HoldoutLook.job_id.in_([j for j in jobs])), (Job, Job.id.in_(jobs))):
                s.execute(delete(M).where(cond).execution_options(synchronize_session=False))
            print(f"Removed {delete_synthetic(s):,} simulated rows and {len(jobs)} job(s).")
    elif a.cmd == "serve":
        from .api import create_app
        create_app(S).run(a.host, a.port, threaded=True, debug=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped. Everything fetched so far is saved.")
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Error: {e}")
