"""The two tests that matter most: find what is there, and find nothing when nothing is there."""
import pytest
from sqlalchemy import select

from alpha_lab import research
from alpha_lab.api import create_app
from alpha_lab.data import synthetic
from alpha_lab.db import HoldoutLook, Hypothesis, Job, Strategy, make_session
from alpha_lab.research import Runner, create_job

FAST = {"engines": ["statistical", "timeseries"], "shortlist": 15, "bootstrap": 300}


def job(S, **extra):
    with S() as s:
        i = create_job(s, "BANKNIFTY", {**FAST, **extra}).id
    return i, Runner(S, i).run()


@pytest.fixture(scope="module")
def found(tmp_path_factory):
    S = make_session(f"sqlite:///{tmp_path_factory.mktemp('p')}/p.db")
    with S() as s:
        synthetic.store(s, sessions=420, seed=3, edge_bps=45)
    return (S, *job(S))


def test_a_real_effect_is_found_with_full_evidence(found):
    S, i, out = found
    assert out["funnel"][-1]["count"] >= 1 and out["synthetic"]
    with S() as s:
        st = s.scalars(select(Strategy)).first()
        h = s.get(Hypothesis, st.hypothesis_id)
        assert st.rule["direction"] == 1 and all(t.get("above") is not None or t.get("upto") is not None for t in st.rule["terms"])
        assert len(h.evidence["gates"]) == 12 and all(g["passed"] for g in h.evidence["gates"])
        for r in s.scalars(select(Hypothesis).where(Hypothesis.status == "rejected")):
            g = r.evidence["gates"]
            assert r.failed_gate and "holdout" not in r.evidence or g[-1]["passed"] is False


@pytest.mark.parametrize("seed", [101, 102])
def test_pure_noise_yields_nothing(tmp_path, seed):
    S = make_session(f"sqlite:///{tmp_path}/n.db")
    with S() as s:
        synthetic.store(s, sessions=420, seed=seed, edge_bps=0)
    _, out = job(S)
    assert out["funnel"][-1]["count"] == 0


def test_holdout_looks_are_remembered_across_runs(found):
    S, i, _ = found
    with S() as s:
        old = {x.signature for x in s.scalars(select(HoldoutLook))}
    assert old
    j, again = job(S)
    # The same effect found again on the same data cannot be confirmed by the holdout it was already judged on.
    assert again["funnel"][-1]["count"] == 0 and again["failed_at"].get("holdout", 0) >= 1
    assert again["prior_runs"] and again["prior_runs"][0]["job"] == i
    with S() as s:
        looks = s.scalars(select(HoldoutLook)).all()
        new = [x for x in looks if x.job_id == j]
        assert all(x.signature not in old for x in new)                  # only ideas never judged on it before
        limits = [h.evidence["gates"][-1]["limit"] for h in s.scalars(select(Hypothesis).where(Hypothesis.job_id == j)) if h.evidence["gates"][-1]["limit"]]
        assert all(x == pytest.approx(.1 / len({l.signature for l in looks})) for x in limits)   # the bar rises with every look
        live = s.scalars(select(Strategy).where(Strategy.status == "approved")).all()
        assert len({x.signature for x in live}) == len(live)              # older versions retired


def test_too_little_history_fails_clearly(tmp_path):
    S = make_session(f"sqlite:///{tmp_path}/s.db")
    with S() as s:
        synthetic.store(s, sessions=40)
        i = create_job(s, "BANKNIFTY").id
    with pytest.raises(ValueError, match="at least 250"):
        Runner(S, i).run()
    with S() as s:
        assert s.get(Job, i).status == "failed" and "250" in s.get(Job, i).error


def test_api(found):
    S, i, _ = found
    launched = []
    c = create_app(S, launched.append).test_client()
    assert c.get("/api/alpha/status").json["execution"] == "PAPER_ONLY"
    items = c.get(f"/api/alpha/candidates?job={i}").json["items"]
    assert items[0]["status"] == "accepted"
    assert c.get(f"/api/alpha/candidates/{items[0]['id']}").json["evidence"]["equity"]
    rejected = next(x for x in items if x["status"] == "rejected")
    assert c.get(f"/api/alpha/candidates/{rejected['id']}").json["diagnosis"]["cause_label"]
    fa = c.get(f"/api/alpha/failures?job={i}").json
    assert fa["summary"]["failed"] == sum(x["status"] == "rejected" for x in items) and fa["summary"]["headline"]
    assert c.get("/api/alpha/candidates/99999").status_code == 404
    assert c.get("/api/alpha/patterns").json["items"]
    st = c.get("/api/alpha/strategies").json[0]
    r = c.post(f"/api/alpha/strategies/{st['id']}/paper/start", json={})
    assert r.status_code == 400 and st["signal"]["action"] == "HOLD"
    assert c.post("/api/alpha/jobs", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/alpha/jobs", data="x").status_code == 415
    assert c.post("/api/alpha/jobs", json={"symbol": "NOPE"}).status_code == 400
    r = c.post("/api/alpha/jobs", json={"symbol": "BANKNIFTY", "options": {"shortlist": 10}})
    assert r.status_code == 201 and launched == [r.json["id"]]
    assert c.post("/api/alpha/jobs", json={"symbol": "BANKNIFTY"}).status_code == 409


def test_coverage_families_and_observations_on_a_real_job(found):
    from alpha_lab.db import Hypothesis, Job, Observation
    from alpha_lab.observations import keep, review
    S, i, out = found
    assert {(c["direction"], c["minutes"]) for c in out["coverage"]} == {(d, m) for d in ("long", "short") for m in (15, 30, 60)}
    assert out["families"]["count"] <= out["families"]["candidates"]
    assert "stt" in out["cost_breakdown"]
    with S() as s:
        hs = s.scalars(select(Hypothesis).where(Hypothesis.job_id == i)).all()
        fams = {}
        for h in hs:
            f = h.evidence["family"]
            assert h.id in f["member_ids"] and f["lead_id"] in f["member_ids"]
            fams.setdefault(f["family"], set()).add(f["lead_id"])
        assert all(len(v) == 1 for v in fams.values())
        h = next(h for h in hs if h.status == "rejected")
        o = keep(s, h.id, "worth watching")
        assert keep(s, h.id).id == o.id                                     # keeping twice changes nothing
        frozen = dict(o.rule)
        assert all(t.get("above") is not None or t.get("upto") is not None for t in frozen["terms"] if "f" in t)
        r = review(s, o)
        assert r["checks"][0]["kind"] == "New data" and r["checks"][0]["trades"] == 0   # nothing after the job's data yet
        assert any(c["kind"] == "Other index" and c["symbol"] == "NIFTY" for c in r["checks"])
        assert s.get(Observation, o.id).rule == frozen
