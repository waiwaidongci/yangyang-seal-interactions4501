"""End-to-end protocol tests against a real PostgreSQL database."""
import threading
from uuid import uuid4

import pytest

from src.domain import blind as b
from src.errors import Problem
from src.models import blind as m
from src.schemas.blind import BlindSessionCreate
from src.services import blind as svc


def _ids(ds):
    return [row["id"] for row in ds["rows"]]


def _create(ds, actors, alphas, train, blind, code=None, gain_line=0.05):
    ids = _ids(ds)
    payload = BlindSessionCreate(
        code=code or f"BS-T-{uuid4().hex[:10]}",
        dataset_id=ds["id"], candidate_alphas=alphas,
        training_ids=ids[train[0]:train[1]], blind_ids=ids[blind[0]:blind[1]],
        gain_line=gain_line,
    )
    return svc.create_session(payload, actors["analyst"]["user"]["id"], None)


def _winner_key(decision):
    return decision["selection"]["selected"]["candidate_key"]


def test_full_flow_seal_idempotency_unblind_selection(db_pool, actors, demo_dataset):
    ds = demo_dataset
    analyst = actors["analyst"]["user"]["id"]
    reviewer = actors["reviewer"]["user"]["id"]
    session = _create(ds, actors, [0.1, 0.5, 1.0], (0, 120), (120, 150),
                      code=f"BS-FULL-{uuid4().hex[:8]}")
    sid = session["id"]

    # Unblind before 封齐 is rejected.
    with pytest.raises(Problem) as exc:
        svc.unblind_session(sid, reviewer)
    assert exc.value.code == "not_sealed"

    sealed = svc.seal_session(sid, analyst)
    assert sealed["sealed"] is True
    assert sealed["sealed_count"] == 3
    assert sealed["candidate_count"] == 3
    first_hashes = [s["seal_hash"] for s in sealed["session"]["seals"]]
    assert all(len(h) == 64 for h in first_hashes)

    # Re-running seal reuses every committed seal: no duplicate ledger rows.
    again = svc.seal_session(sid, analyst)
    assert again["reused_candidate_indexes"] == [0, 1, 2]
    assert [s["seal_hash"] for s in again["session"]["seals"]] == first_hashes
    with db_pool.connection() as conn:
        ledger = conn.execute(
            "SELECT count(*) AS n FROM blind_confirmations WHERE session_id=%s AND action='candidate_seal'",
            (sid,),
        ).fetchone()["n"]
        assert ledger == 3

    decision = svc.unblind_session(sid, reviewer)
    assert decision["status"] == "revealed"
    evaluation = decision["evaluation"]
    assert evaluation["selection"]["outcome"] == "selected"
    candidates = evaluation["candidates"]
    eligible = [c for c in candidates if c["eligible"]]
    expected = min(eligible, key=lambda c: (c["blind_mae_n"], c["ridge_alpha"], c["candidate_index"]))
    assert _winner_key(decision) == expected["candidate_key"]
    # The readback carries the ordered confirmation basis.
    actions = [c["action"] for c in decision["confirmations"]]
    assert actions == ["session_created", "candidate_seal", "candidate_seal",
                       "candidate_seal", "session_sealed", "unblind"]

    # Repeated unblind is idempotent and returns the same basis.
    replay = svc.unblind_session(sid, reviewer)
    assert replay["status"] == "revealed"
    assert _winner_key(replay) == _winner_key(decision)

    with db_pool.connection() as conn:
        revealed = m.revealed_observation_ids(conn, ds["checksum"])
        assert set(_ids(ds)[120:150]) <= revealed


def test_shared_blind_pool_reveal_rules_and_rebase(db_pool, actors, demo_dataset):
    ds = demo_dataset
    analyst = actors["analyst"]["user"]["id"]
    reviewer = actors["reviewer"]["user"]["id"]
    ids = _ids(ds)

    # A opens panel 131..160; it must be fully sealed before its unblind.
    session_a = _create(ds, actors, [0.5], (0, 100), (130, 160), code=f"BS-A-{uuid4().hex[:8]}")
    sid_a = session_a["id"]
    seal_a = svc.seal_session(sid_a, analyst)
    assert seal_a["sealed"] is True

    # C is fully sealed BEFORE A is unblinded and shares coupons 131..135
    # and 161..165.
    payload_c = BlindSessionCreate(
        code=f"BS-C-{uuid4().hex[:8]}", dataset_id=ds["id"], candidate_alphas=[0.2, 0.8],
        training_ids=ids[0:100], blind_ids=ids[130:135] + ids[160:165],
    )
    session_c = svc.create_session(payload_c, analyst, None)
    sid_c = session_c["id"]
    seal_c = svc.seal_session(sid_c, analyst)
    assert seal_c["sealed"] is True

    # B is created (sharing 131..140) but never sealed when A is opened.
    payload_b = BlindSessionCreate(
        code=f"BS-B-{uuid4().hex[:8]}", dataset_id=ds["id"], candidate_alphas=[0.1, 2.0],
        training_ids=ids[0:100], blind_ids=ids[130:140] + ids[170:180],
    )
    session_b = svc.create_session(payload_b, analyst, None)
    sid_b = session_b["id"]

    decision_a = svc.unblind_session(sid_a, reviewer)
    assert decision_a["status"] == "revealed"
    unblind_seq = [c["seq"] for c in decision_a["confirmations"] if c["action"] == "unblind"][0]

    # The unsealed sharing session B is flagged stale and blocked from sealing.
    detail_b = svc.session_detail(sid_b)
    assert detail_b["blind_stale"] is True
    assert detail_b["stale_from_seq"] == unblind_seq
    with pytest.raises(Problem) as exc:
        svc.seal_session(sid_b, analyst)
    assert exc.value.code == "rebase_required"

    # The already-sealed C is untouched and reviews normally.
    detail_c = svc.session_detail(sid_c)
    assert detail_c["status"] == "sealed"
    assert detail_c["blind_stale"] is False
    decision_c = svc.unblind_session(sid_c, reviewer)
    assert decision_c["status"] == "revealed"
    assert decision_c["evaluation"]["selection"]["outcome"] == "selected"

    # B rebases onto deterministic unrevealed coupons (101..110 replace 131..140).
    rebased = svc.rebase_session(sid_b, analyst, "shared samples opened by A")
    swapped = rebased["swapped"]
    assert [item["observation_id"] for item in swapped] == ids[130:140]
    assert [item["replacement_id"] for item in swapped] == ids[100:110]
    detail_b2 = rebased["session"]
    assert detail_b2["panel_revision"] == 2
    assert detail_b2["blind_stale"] is False
    assert detail_b2["blind_ids"] == ids[100:110] + ids[170:180]
    assert detail_b2["seals"] == []  # old revision seals never existed / are excluded

    # After swapping, B seals and reviews on fresh blind samples.
    seal_b = svc.seal_session(sid_b, analyst)
    assert seal_b["sealed"] is True
    decision_b = svc.unblind_session(sid_b, reviewer)
    assert decision_b["status"] == "revealed"
    assert decision_b["evaluation"]["selection"]["outcome"] == "selected"

    # Rebased replacements must be registered in the shared pool and their
    # reveal must be visible globally (regression: rebase previously skipped
    # registry registration for the replacement coupons).
    with db_pool.connection() as conn:
        revealed = m.revealed_observation_ids(conn, ds["checksum"])
        assert set(ids[100:110]) <= revealed   # deterministic replacements
        assert set(ids[170:180]) <= revealed   # unrevealed members kept in panel

    # A rebase after sealing is rejected.
    with pytest.raises(Problem) as exc:
        svc.rebase_session(sid_a, analyst, "too late")
    assert exc.value.code == "rebase_locked"


def test_interrupted_resume_reuses_committed_candidate_seal(db_pool, actors, demo_dataset):
    ds = demo_dataset
    analyst = actors["analyst"]["user"]["id"]
    ids = _ids(ds)
    session = _create(ds, actors, [0.1, 0.5, 1.0], (0, 120), (120, 150),
                      code=f"BS-RESUME-{uuid4().hex[:8]}")
    sid = session["id"]
    rows_by_id = {row["id"]: row for row in ds["rows"]}

    # Simulate a crash after candidate 0's seal transaction committed.
    predictions0 = b.predict_blind(rows_by_id, ids[0:120], ids[120:150], 0.1)
    digest0 = b.seal_digest(
        session_id=sid, panel_revision=1, candidate_index=0, alpha=0.1,
        dataset_checksum=ds["checksum"], training_ids=ids[0:120],
        blind_ids=ids[120:150], predictions=predictions0,
    )
    with db_pool.connection() as conn:
        conf = m.insert_confirmation(
            conn, session_id=sid, action="candidate_seal", panel_revision=1,
            candidate_index=0, actor_id=analyst, detail={"seal_hash": digest0},
        )
        m.insert_seal(
            conn, session_id=sid, revision=1, candidate_index=0, alpha=0.1,
            candidate_key=b.candidate_key(0.1, 0), predictions=predictions0,
            seal_hash=digest0, training_fingerprint="f" * 64,
            confirmation_seq=conf["seq"], actor_id=analyst,
        )
        m.touch_status(conn, sid, "sealing")

    result = svc.seal_session(sid, analyst)
    assert 0 in result["reused_candidate_indexes"]
    assert result["sealed_count"] == 3
    with db_pool.connection() as conn:
        seals = m.list_seals(conn, sid, revision=1)
        assert [s["candidate_index"] for s in seals] == [0, 1, 2]
        assert seals[0]["seal_hash"] == digest0
        assert conn.execute(
            "SELECT count(*) AS n FROM blind_candidate_seals WHERE session_id=%s", (sid,)
        ).fetchone()["n"] == 3


def test_concurrent_double_seal_creates_no_duplicates(db_pool, actors, demo_dataset):
    ds = demo_dataset
    analyst = actors["analyst"]["user"]["id"]
    session = _create(ds, actors, [0.1, 0.5, 1.0, 2.0], (0, 120), (120, 150),
                      code=f"BS-RACE-SEAL-{uuid4().hex[:8]}")
    sid = session["id"]
    outcomes = []

    def run():
        try:
            outcomes.append(("ok", svc.seal_session(sid, analyst)))
        except Exception as error:  # noqa: BLE001
            outcomes.append(("error", error))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert all(kind == "ok" for kind, _ in outcomes), outcomes
    with db_pool.connection() as conn:
        seals = m.list_seals(conn, sid, revision=1)
        assert len(seals) == 4
        assert len({s["candidate_index"] for s in seals}) == 4
        ledger = conn.execute(
            "SELECT count(*) AS n FROM blind_confirmations WHERE session_id=%s AND action='candidate_seal'",
            (sid,),
        ).fetchone()["n"]
        assert ledger == 4
        state = m.retrieve_session(conn, sid)["status"]
        assert state == "sealed"


def test_concurrent_seal_and_unblind_are_adjucated_consistently(db_pool, actors, demo_dataset):
    ds = demo_dataset
    analyst = actors["analyst"]["user"]["id"]
    reviewer = actors["reviewer"]["user"]["id"]
    session = _create(ds, actors, [0.5], (0, 120), (120, 140),
                      code=f"BS-RACE-OPEN-{uuid4().hex[:8]}")
    sid = session["id"]
    barrier = threading.Barrier(2)
    results = {}

    def seal_worker():
        barrier.wait()
        try:
            results["seal"] = ("ok", svc.seal_session(sid, analyst))
        except Exception as error:  # noqa: BLE001
            results["seal"] = ("error", error)

    def unblind_worker():
        barrier.wait()
        try:
            results["unblind"] = ("ok", svc.unblind_session(sid, reviewer))
        except Problem as error:
            results["unblind"] = ("problem", error)
        except Exception as error:  # noqa: BLE001
            results["unblind"] = ("error", error)

    threads = [threading.Thread(target=seal_worker), threading.Thread(target=unblind_worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert results["seal"][0] == "ok"
    kind, payload = results["unblind"]
    with db_pool.connection() as conn:
        state = m.retrieve_session(conn, sid)["status"]
        unblind_count = conn.execute(
            "SELECT count(*) AS n FROM blind_confirmations WHERE session_id=%s AND action='unblind'",
            (sid,),
        ).fetchone()["n"]
    if kind == "ok":
        assert state == "revealed"
        assert unblind_count == 1
        assert payload["evaluation"] is not None and payload["evaluation"]["selection"] is not None
    else:
        # The unblind confirmation did not precede 封齐: it must be a clean 409.
        assert kind == "problem" and payload.code == "not_sealed"
        assert state == "sealed"
        assert unblind_count == 0
        # Sequential unblind after the race completes normally.
        decision = svc.unblind_session(sid, reviewer)
        assert decision["status"] == "revealed"
