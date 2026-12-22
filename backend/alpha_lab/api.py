"""REST API. Mounts on its own (`create_app`) or inside the existing Flask backend
(`app.register_blueprint(blueprint())`)."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

from flask import Blueprint, Flask, abort, jsonify, request
from sqlalchemy import func, select

from .config import SYMBOLS, ResearchConfig
from .data.store import coverage
from .db import HoldoutLook, Hypothesis, Job, Observation, PaperPosition, Pattern, Strategy, make_session, now_ist
from .paper import engine as paper
from .research import create_job
from .validation import failure
from .validation.gates import GATES

ORIGINS = {o.strip() for o in os.environ.get(
    "ALPHA_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001").split(",") if o.strip()}


def _plain(v):
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return v


def _row(obj, *names):
    return {n: _plain(getattr(obj, n)) for n in names}


def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True


def _reap(s):
    """A job whose process has died must not look as if it were still running."""
    for j in s.scalars(select(Job).where(Job.status.in_(["queued", "running"]))):
        old = j.created_at and (now_ist() - j.created_at).total_seconds() > 60
        if (j.pid and not _alive(j.pid)) or (not j.pid and old):
            j.status, j.stage, j.error, j.finished_at = "failed", "Stopped", "The research process ended unexpectedly.", now_ist()
    s.commit()


def blueprint(sessions=None, launch=None) -> Blueprint:
    S = sessions or make_session()
    bp = Blueprint("alpha_lab", __name__, url_prefix="/api/alpha")

    def spawn(job_id: int):
        env = {**os.environ}
        env.setdefault("PYTHONPATH", str(Path(__file__).parent.parent))
        p = subprocess.Popen([sys.executable, "-m", "alpha_lab.cli", "run-job", str(job_id)], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with S() as s:
            s.get(Job, job_id).pid = p.pid
            s.commit()
        import threading
        threading.Thread(target=p.wait, daemon=True).start()   # so a finished job is not left as a zombie

    start_job = launch or spawn

    @bp.before_request
    def same_site_only():
        # There is no login, so another website open in the browser must not be able to post here.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("Origin")
            if origin and origin not in ORIGINS and urlparse(origin).netloc != request.host:
                abort(403, "Requests from other websites are not allowed.")
            if not request.is_json:
                abort(415, "Send JSON.")

    @bp.after_request
    def cors(resp):
        origin = request.headers.get("Origin")
        if origin in ORIGINS:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Vary"] = "Origin"
        return resp

    @bp.errorhandler(400)
    @bp.errorhandler(403)
    @bp.errorhandler(404)
    @bp.errorhandler(409)
    @bp.errorhandler(415)
    def problem(e):
        return jsonify(error=e.description), e.code

    @bp.errorhandler(paper.PaperError)
    @bp.errorhandler(ValueError)
    def bad(e):
        return jsonify(error=str(e)), 400

    def job_dict(j, full=False):
        d = _row(j, "id", "symbol", "status", "stage", "progress", "error", "created_at", "finished_at")
        d["summary"] = j.summary or {}
        if full:
            d["config"] = j.config
        return d

    def latest(s, job_id):
        if job_id:
            return job_id
        return s.scalar(select(func.max(Job.id)).where(Job.status == "done"))

    @bp.get("/status")
    def status():
        with S() as s:
            cov = [{**c, "from": _plain(c["from"]), "to": _plain(c["to"])} for c in coverage(s)]
            return jsonify(coverage=cov, synthetic=any(c["synthetic"] for c in cov), symbols=SYMBOLS, execution="PAPER_ONLY",
                           defaults=ResearchConfig().to_dict(), gates=[{"key": k, "name": n} for k, n in GATES],
                           holdout_looks=s.scalar(select(func.count()).select_from(HoldoutLook)))

    @bp.get("/jobs")
    def jobs():
        with S() as s:
            _reap(s)
            return jsonify([job_dict(j) for j in s.scalars(select(Job).order_by(Job.id.desc()).limit(50))])

    @bp.get("/jobs/<int:i>")
    def job(i):
        with S() as s:
            return jsonify(job_dict(s.get(Job, i) or abort(404, "No such job"), True))

    @bp.post("/jobs")
    def new_job():
        body = request.get_json()
        with S() as s:
            _reap(s)
            if s.scalar(select(Job.id).where(Job.status.in_(["queued", "running"]))):
                abort(409, "A discovery job is already running. Wait for it to finish.")
            j = create_job(s, body.get("symbol", "BANKNIFTY"), body.get("options"))
            out = job_dict(j)
        start_job(out["id"])
        return jsonify(out), 201

    @bp.get("/jobs/<int:i>/diagnosis")
    def diagnosis(i):
        with S() as s:
            j = s.get(Job, i) or abort(404, "No such job")
            return jsonify((j.summary or {}).get("diagnosis"))

    @bp.post("/jobs/<int:i>/diagnosis")
    def run_diagnosis(i):
        from .diagnosis import run
        with S() as s:
            j = s.get(Job, i) or abort(404, "No such job")
            d = run(s, i)
            j.summary = {**(j.summary or {}), "diagnosis": d}
            s.commit()
            return jsonify(d)

    @bp.get("/registered")
    def registered():
        from . import prereg
        with S() as s:
            return jsonify(prereg.listing(s, request.args.get("symbol")))

    @bp.post("/registered")
    def register_hypothesis():
        from . import prereg
        body = request.get_json(silent=True) or {}
        with S() as s:
            try:
                # Catalogue settings only: changing settings is a new hypothesis, made deliberately from the command line.
                r = prereg.register(s, body.get("symbol", "BANKNIFTY"), body.get("key", ""))
            except ValueError as e:
                abort(400, str(e))
            return jsonify({"id": r.id, "signature": r.signature}), 201

    @bp.post("/registered/run")
    def run_registered():
        from . import prereg
        body = request.get_json(silent=True) or {}
        with S() as s:
            try:
                return jsonify(prereg.run(s, body.get("symbol", "BANKNIFTY")))
            except ValueError as e:
                abort(400, str(e))

    @bp.get("/patterns")
    def patterns():
        with S() as s:
            jid = latest(s, request.args.get("job", type=int))
            q = select(Pattern).where(Pattern.job_id == jid).order_by(Pattern.id)
            return jsonify(job=jid, items=[_row(p, "id", "engine", "title", "detail", "data") for p in s.scalars(q)])

    def brief(h):
        d = _row(h, "id", "job_id", "symbol", "engine", "title", "status", "failed_gate", "score", "discovery")
        v = h.evidence.get("validation", {})
        d["validation"] = {k: v.get(k) for k in ("trades", "gross", "gross_t", "net", "t", "p", "win_rate", "interval", "gross_interval")}
        d["passed"] = sum(g["passed"] is True for g in h.evidence["gates"])
        d["gates"] = [{"key": g["key"], "passed": g["passed"]} for g in h.evidence["gates"]]
        return d

    @bp.get("/candidates")
    def candidates():
        with S() as s:
            jid = latest(s, request.args.get("job", type=int))
            items = [brief(h) for h in s.scalars(select(Hypothesis).where(Hypothesis.job_id == jid))]
            items.sort(key=lambda d: (d["status"] != "accepted", -d["passed"], -(d["validation"]["t"] or -99)))
            return jsonify(job=jid, items=items)

    def analysis_input(s, h):
        job = s.get(Job, h.job_id)
        summ = job.summary or {}
        return job.config, summ.get("cost_bps"), ((summ.get("periods") or {}).get("validation") or [None] * 3)[2]

    @bp.get("/candidates/<int:i>")
    def candidate(i):
        with S() as s:
            h = s.get(Hypothesis, i) or abort(404, "No such candidate")
            cfg, cost, sessions = analysis_input(s, h)
            row = {"status": h.status, "failed_gate": h.failed_gate, "evidence": h.evidence, "discovery": h.discovery}
            obs = s.scalar(select(Observation).where(Observation.hypothesis_id == h.id))
            return jsonify({**brief(h), "spec": h.spec, "evidence": h.evidence, "created_at": _plain(h.created_at),
                            "diagnosis": failure.diagnose(row, cfg, cost, sessions), "observation": obs.id if obs else None})

    @bp.get("/failures")
    def failures():
        with S() as s:
            jid = latest(s, request.args.get("job", type=int))
            job = s.get(Job, jid) if jid else None
            if job is None:
                return jsonify(job=None, summary=None, items=[])
            hs = [{"id": h.id, "title": h.title, "engine": h.engine, "status": h.status, "failed_gate": h.failed_gate,
                   "evidence": h.evidence, "discovery": h.discovery, "spec": h.spec}
                  for h in s.scalars(select(Hypothesis).where(Hypothesis.job_id == jid).order_by(Hypothesis.id))]
            return jsonify(job=jid, symbol=job.symbol, **failure.job_report(hs, job.config, (job.summary or {}).get("cost_bps"), job.summary))

    @bp.post("/candidates/<int:i>/observe")
    def observe(i):
        from .observations import keep
        with S() as s:
            o = keep(s, i, (request.get_json() or {}).get("note", ""))
            return jsonify(id=o.id, hypothesis_id=o.hypothesis_id), 201

    @bp.get("/observations")
    def observations():
        with S() as s:
            return jsonify([{"id": o.id, "hypothesis_id": o.hypothesis_id, "symbol": o.symbol, "note": o.note, "kept": _plain(o.created_at),
                             "data_end": _plain(o.data_end), "title": s.get(Hypothesis, o.hypothesis_id).title}
                            for o in s.scalars(select(Observation).order_by(Observation.id))])

    @bp.get("/observations/<int:i>/review")
    def observation_review(i):
        from .observations import review
        with S() as s:
            return jsonify(review(s, s.get(Observation, i) or abort(404, "No such observation")))

    @bp.get("/costs")
    def cost_view():
        from .cost_report import report
        sym = request.args.get("symbol", "BANKNIFTY")
        if sym not in SYMBOLS:
            abort(400, "Unknown symbol")
        with S() as s:
            r = report(s, sym, hypothesis_id=request.args.get("hypothesis", type=int))
            if "breakdown" in r:
                r["breakdown"] = {k: _plain(v) for k, v in r["breakdown"].items()}
            return jsonify(r)

    def strat(s, st):
        d = _row(st, "id", "hypothesis_id", "version", "symbol", "title", "rule", "structure", "spread_replay", "expectancy", "score", "status",
                 "synthetic", "paper_from", "last_bar", "decay", "created_at")
        rows = list(s.scalars(select(PaperPosition).where(PaperPosition.strategy_id == st.id).order_by(PaperPosition.id)))
        closed = [p for p in rows if p.status == "closed"]
        d["paper"] = {"closed": len(closed), "net_rupees": sum(p.net_rupees for p in closed),
                      "net_bps": sum(p.net_bps for p in closed) / len(closed) if closed else None,
                      "win_rate": sum(p.net_bps > 0 for p in closed) / len(closed) if closed else None,
                      "open": sum(p.status in ("open", "pending") for p in rows)}
        a = paper.current_action(s, st)
        d["signal"] = {**a, "ts": _plain(a["ts"])}
        return d

    @bp.get("/strategies")
    def strategies():
        with S() as s:
            return jsonify([strat(s, x) for x in s.scalars(select(Strategy).order_by(Strategy.score.desc()))])

    @bp.get("/strategies/<int:i>/positions")
    def positions(i):
        with S() as s:
            q = select(PaperPosition).where(PaperPosition.strategy_id == i).order_by(PaperPosition.id.desc()).limit(500)
            return jsonify([_row(p, "id", "status", "direction", "signal_ts", "entry_ts", "entry_price", "exit_ts", "exit_price", "qty", "legs",
                                 "gross_bps", "net_bps", "net_rupees", "note") for p in s.scalars(q)])

    @bp.post("/strategies/<int:i>/paper/start")
    def start(i):
        with S() as s:
            return jsonify(strat(s, paper.start(s, i, request.get_json().get("structure", "futures"))))

    @bp.post("/strategies/<int:i>/paper/stop")
    def stop(i):
        with S() as s:
            return jsonify(strat(s, paper.stop(s, i)))

    return bp


def create_app(sessions=None, launch=None) -> Flask:
    app = Flask(__name__)
    app.register_blueprint(blueprint(sessions, launch))
    app.get("/health")(lambda: {"ok": True})
    return app
