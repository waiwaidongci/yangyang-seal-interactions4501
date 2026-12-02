"""Business orchestration for the sealed blind-session protocol.

State machine (per session)::

    registered --(first candidate seal)--> sealing --(all candidates sealed)--> sealed
    sealed --(reviewer unblind + gain-line selection)--> revealed

After another session opens shared blind samples, an unsealed session is
flagged ``blind_stale`` and must ``rebase`` onto unrevealed coupons (which
bumps the panel revision and supersedes its partial seals) before sealing.

All confirmation critical sections take a single Postgres advisory lock, so
concurrent 封存/揭盲 are linearised in commit (confirmation) order.
"""
import logging
from uuid import uuid4

from psycopg.errors import UniqueViolation

from src.database import pool
from src.domain import blind as domain
from src.domain.algorithm import FEATURES
from src.enums import BlindSessionState
from src.errors import Problem
from src.models import audit, blind as model, datasets as dataset_model
from src.schemas.blind import BlindSessionCreate

logger = logging.getLogger(__name__)

_SEAL_COLUMNS = (
    "id", "session_id", "panel_revision", "candidate_index", "candidate_key",
    "predictions", "seal_hash", "training_fingerprint", "confirmation_seq",
    "sealed_by", "sealed_at", "superseded",
)


def _session_or_404(conn, session_id):
    session = model.retrieve_session(conn, session_id)
    if session is None:
        raise Problem(404, "blind_session_missing", "Blind session was not found.")
    return session


def _dataset_or_404(conn, dataset_id):
    dataset = dataset_model.retrieve(conn, dataset_id)
    if dataset is None:
        raise Problem(404, "dataset_missing", "Observation batch was not found.")
    return dataset


def _seal_payload(row) -> dict:
    payload = {column: row[column] for column in _SEAL_COLUMNS}
    payload["ridge_alpha"] = float(row["alpha"])
    return payload


def _detail_dict(session, seals) -> dict:
    return {
        "id": session["id"],
        "code": session["code"],
        "dataset_id": session["dataset_id"],
        "created_by": session["created_by"],
        "status": session["status"],
        "candidate_alphas": session["candidate_alphas"],
        "gain_line": session["gain_line"],
        "panel_revision": session["panel_revision"],
        "training_ids": session["training_ids"],
        "blind_ids": session["blind_ids"],
        "panel_history": session["panel_history"],
        "blind_stale": session["blind_stale"],
        "stale_from_seq": session["stale_from_seq"],
        "stale_session_id": session["stale_session_id"],
        "sealed_at": session["sealed_at"],
        "sealed_seq": session["sealed_seq"],
        "unblinded_at": session["unblinded_at"],
        "unblind_seq": session["unblind_seq"],
        "evaluation": session["evaluation"],
        "request_key": session["request_key"],
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "seals": [_seal_payload(row) for row in seals],
    }


def session_detail(session_id) -> dict:
    with pool.connection() as conn:
        session = _session_or_404(conn, session_id)
        seals = model.list_seals(conn, session["id"], revision=session["panel_revision"])
        return _detail_dict(session, seals)


def list_sessions(status, limit, offset):
    with pool.connection() as conn:
        return model.list_sessions(conn, status.value if status else None, limit, offset)


def list_samples(status, limit, offset):
    with pool.connection() as conn:
        return model.list_samples(conn, status.value if status else None, limit, offset)


def _assert_same_request(existing: dict, data: BlindSessionCreate, alphas: list[float]) -> None:
    if (
        existing["dataset_id"] != data.dataset_id
        or [float(a) for a in existing["candidate_alphas"]] != alphas
        or list(existing["training_ids"]) != data.training_ids
        or list(existing["blind_ids"]) != data.blind_ids
        or float(existing["gain_line"]) != float(data.gain_line)
    ):
        raise Problem(409, "request_key_conflict",
                       "Use a different Idempotency-Key for a different blind session plan.")


def create_session(data: BlindSessionCreate, actor_id, request_key):
    try:
        alphas = data.checked_alphas()
    except ValueError as error:
        raise Problem(422, "invalid_candidate", str(error)) from None

    with pool.connection() as conn:
        dataset = _dataset_or_404(conn, data.dataset_id)
        try:
            plan = domain.validate_plan(
                dataset["rows"], data.training_ids, data.blind_ids, alphas, data.gain_line,
            )
        except domain.BlindPlanError as error:
            raise Problem(422, "invalid_blind_plan", str(error)) from None

        if request_key:
            existing = model.by_request_key(conn, actor_id, request_key)
            if existing is not None:
                _assert_same_request(existing, data, plan["candidate_alphas"])
                return existing

        code = data.code or f"BS-{uuid4().hex[:10].upper()}"
        samples = [
            {
                "sample_key": domain.sample_key(dataset["checksum"], identifier),
                "dataset_id": dataset["id"],
                "dataset_checksum": dataset["checksum"],
                "observation_id": identifier,
                "features": {field: plan["rows_by_id"][identifier][field] for field in FEATURES},
                "peel_n": plan["rows_by_id"][identifier]["peel_n"],
            }
            for identifier in plan["blind_ids"]
        ]
        try:
            session = model.insert_session(
                conn, code=code, dataset_id=dataset["id"], actor_id=actor_id,
                alphas=plan["candidate_alphas"], gain_line=plan["gain_line"],
                training_ids=plan["training_ids"], blind_ids=plan["blind_ids"],
                request_key=request_key,
            )
            if session is None:
                # Concurrent replay with the same idempotency key won the race.
                session = model.by_request_key(conn, actor_id, request_key)
                if session is None:  # pragma: no cover - defensive
                    raise Problem(409, "blind_session_conflict", "Session could not be created.")
                _assert_same_request(session, data, plan["candidate_alphas"])
                return session
            model.register_samples(conn, dataset_id=dataset["id"], samples=samples)
            model.insert_confirmation(
                conn, session_id=session["id"], action="session_created",
                panel_revision=1, actor_id=actor_id,
                detail={
                    "code": code, "candidate_count": len(plan["candidate_alphas"]),
                    "training_count": len(plan["training_ids"]),
                    "blind_count": len(plan["blind_ids"]),
                    "gain_line": plan["gain_line"],
                },
            )
            audit.record(conn, actor_id, "blind.session.created", session["id"], {
                "code": code, "candidates": plan["candidate_alphas"],
                "training": len(plan["training_ids"]), "blind": len(plan["blind_ids"]),
            })
        except UniqueViolation as error:
            raise Problem(409, "blind_code_conflict", "A blind session with this code already exists.") from error
        return session


def _panel_is_contaminated(conn, dataset_checksum: str, blind_ids: list[str]) -> set[str]:
    revealed = model.revealed_observation_ids(conn, dataset_checksum)
    return set(blind_ids) & revealed


def seal_session(session_id, actor_id) -> dict:
    with pool.connection() as conn:
        session = _session_or_404(conn, session_id)
        if session["status"] == "revealed":
            raise Problem(409, "session_revealed", "A revealed session cannot be sealed again.")
        dataset = _dataset_or_404(conn, session["dataset_id"])

    revision = session["panel_revision"]
    alphas = [float(value) for value in session["candidate_alphas"]]
    training_ids = list(session["training_ids"])
    blind_ids = list(session["blind_ids"])
    rows_by_id = {row["id"]: row for row in dataset["rows"]}
    checksum = dataset["checksum"]
    training_fingerprint = domain.canonical_digest(
        {"dataset_sha256": checksum, "training_ids": training_ids}
    )

    with pool.connection() as conn:
        contaminated = _panel_is_contaminated(conn, checksum, blind_ids)
    if session["blind_stale"] or contaminated:
        raise Problem(
            409, "rebase_required",
            "面板中已有盲样被其他场揭盲；请先 rebase 换用未揭盲样本并重算，再封存。",
        )

    receipts = []
    reused_indexes = []
    for index, alpha in enumerate(alphas):
        with pool.connection() as conn:
            existing = model.seal_for_candidate(conn, session_id, revision, index)
        if existing is not None and not existing["superseded"]:
            receipts.append(existing)
            reused_indexes.append(index)
            continue

        try:
            predictions = domain.predict_blind(rows_by_id, training_ids, blind_ids, alpha)
        except Exception:  # noqa: BLE001 - surface as a controlled 422/500 via log
            logger.exception("Blind candidate %s fit failed for session %s", index, session_id)
            raise Problem(422, "candidate_fit_failed",
                           f"Candidate {domain.candidate_key(alpha, index)} could not be fitted.") from None

        digest = domain.seal_digest(
            session_id=session_id, panel_revision=revision, candidate_index=index, alpha=alpha,
            dataset_checksum=checksum, training_ids=training_ids, blind_ids=blind_ids,
            predictions=predictions,
        )

        with pool.connection() as conn:
            model.lock_confirmation_order(conn)
            current = model.retrieve_session(conn, session_id, lock=True)
            if current is None:
                raise Problem(404, "blind_session_missing", "Blind session was not found.")
            if current["status"] == "revealed":
                raise Problem(409, "session_revealed", "A revealed session cannot be sealed again.")
            if current["panel_revision"] != revision or current["blind_stale"]:
                raise Problem(409, "rebase_required",
                              "面板已更换或被揭盲事件标记；请 rebase 后重新封存。")
            if _panel_is_contaminated(conn, checksum, current["blind_ids"]):
                raise Problem(409, "rebase_required",
                               "面板中已有盲样被揭盲；请先 rebase 换用未揭盲样本。")
            winner = model.seal_for_candidate(conn, session_id, revision, index)
            if winner is not None:
                receipts.append(winner)
                reused_indexes.append(index)
                continue
            confirmation = model.insert_confirmation(
                conn, session_id=session_id, action="candidate_seal",
                panel_revision=revision, candidate_index=index, actor_id=actor_id,
                detail={"candidate_key": domain.candidate_key(alpha, index), "seal_hash": digest},
            )
            seal = model.insert_seal(
                conn, session_id=session_id, revision=revision, candidate_index=index,
                alpha=alpha, candidate_key=domain.candidate_key(alpha, index),
                predictions=predictions, seal_hash=digest,
                training_fingerprint=training_fingerprint,
                confirmation_seq=confirmation["seq"], actor_id=actor_id,
            )
            if seal is None:  # pragma: no cover - guarded by the advisory lock + check
                seal = model.seal_for_candidate(conn, session_id, revision, index)
                reused_indexes.append(index)
            else:
                model.touch_status(conn, session_id, "sealing")
                audit.record(conn, actor_id, "blind.candidate.sealed", session_id, {
                    "candidate_index": index, "ridge_alpha": alpha,
                    "confirmation_seq": confirmation["seq"], "seal_hash": digest,
                })
            receipts.append(seal)

    sealed_count = 0
    with pool.connection() as conn:
        model.lock_confirmation_order(conn)
        current = model.retrieve_session(conn, session_id, lock=True)
        if current is None:
            raise Problem(404, "blind_session_missing", "Blind session was not found.")
        if current["status"] == "revealed":
            raise Problem(409, "session_revealed", "A revealed session cannot be sealed again.")
        if current["panel_revision"] != revision or current["blind_stale"] or _panel_is_contaminated(
            conn, checksum, current["blind_ids"]
        ):
            raise Problem(409, "rebase_required", "面板已变更或含已揭盲样本；请 rebase 后重新封存。")
        seals = model.list_seals(conn, session_id, revision=revision)
        sealed_count = len(seals)
        if sealed_count != len(alphas):
            raise Problem(500, "seal_incomplete",
                          f"Only {sealed_count}/{len(alphas)} candidates are sealed.")
        if current["status"] != "sealed":
            confirmation = model.insert_confirmation(
                conn, session_id=session_id, action="session_sealed",
                panel_revision=revision, actor_id=actor_id,
                detail={"candidate_count": len(alphas), "seal_hashes": [s["seal_hash"] for s in seals]},
            )
            model.mark_session_sealed(conn, session_id, confirmation["seq"])
            audit.record(conn, actor_id, "blind.session.sealed", session_id, {
                "confirmation_seq": confirmation["seq"], "candidate_count": len(alphas),
            })

    detail = session_detail(session_id)
    return {
        "session": detail,
        "sealed": detail["status"] == "sealed",
        "sealed_count": sealed_count,
        "candidate_count": len(alphas),
        "reused_candidate_indexes": sorted(set(reused_indexes)),
    }


def unblind_session(session_id, actor_id) -> dict:
    with pool.connection() as conn:
        session = _session_or_404(conn, session_id)
        if session["status"] == "revealed":
            return decision_payload(session_id)
        if session["status"] != BlindSessionState.SEALED:
            raise Problem(409, "not_sealed",
                           "预测未全部封齐：所有候选封存完成后才能揭盲公开盲样实测。")
        dataset = _dataset_or_404(conn, session["dataset_id"])
        seals = model.list_seals(conn, session_id, revision=session["panel_revision"])

    alphas = [float(value) for value in session["candidate_alphas"]]
    if len(seals) != len(alphas):
        raise Problem(409, "not_sealed", "候选封存数量与预定候选不一致，不能揭盲。")

    evaluation = domain.evaluate_session(
        rows=dataset["rows"], dataset_checksum=dataset["checksum"],
        training_ids=list(session["training_ids"]), blind_ids=list(session["blind_ids"]),
        seals=[_seal_payload(row) for row in seals], gain_line=float(session["gain_line"]),
    )
    sample_keys = [
        domain.sample_key(dataset["checksum"], identifier)
        for identifier in session["blind_ids"]
    ]
    key_to_observation = dict(zip(sample_keys, list(session["blind_ids"])))

    with pool.connection() as conn:
        model.lock_confirmation_order(conn)
        current = model.retrieve_session(conn, session_id, lock=True)
        if current["status"] == "revealed":
            # Concurrent unblind confirmed first; the winner's basis is returned.
            return decision_payload(session_id)
        if current["status"] != BlindSessionState.SEALED:
            raise Problem(409, "not_sealed", "封存状态在确认裁决中发生变化，揭盲未执行。")

        confirmation = model.insert_confirmation(
            conn, session_id=session_id, action="unblind",
            panel_revision=current["panel_revision"], actor_id=actor_id,
            detail={
                "outcome": evaluation["selection"]["outcome"],
                "selected": evaluation["selection"]["selected"],
                "eligible_count": evaluation["selection"]["eligible_count"],
            },
        )
        seq = confirmation["seq"]
        opened_rows = model.reveal_samples(conn, sample_keys, session_id, seq)
        newly_opened = {key_to_observation[row["sample_key"]] for row in opened_rows}
        affected = model.mark_open_sessions_stale(
            conn,
            revealed_by_checksum={dataset["checksum"]: newly_opened},
            unblind_seq=seq, source_session_id=session_id,
        )
        model.apply_reveal(conn, session_id, evaluation, seq)
        audit.record(conn, actor_id, "blind.unblinded", session_id, {
            "confirmation_seq": seq,
            "outcome": evaluation["selection"]["outcome"],
            "selected": evaluation["selection"]["selected"],
            "newly_revealed_samples": sorted(newly_opened),
            "stale_sessions": [str(item["session_id"]) for item in affected],
        })

    return decision_payload(session_id)


def rebase_session(session_id, actor_id, reason: str) -> dict:
    with pool.connection() as conn:
        session = _session_or_404(conn, session_id)
        if session["status"] in (BlindSessionState.SEALED, BlindSessionState.REVEALED):
            raise Problem(409, "rebase_locked",
                          "已封齐预测的场照常评审，不能更换盲样；只有未封齐的场需要换样重算。")
        dataset = _dataset_or_404(conn, session["dataset_id"])

    try:
        with pool.connection() as conn:
            model.lock_confirmation_order(conn)
            current = model.retrieve_session(conn, session_id, lock=True)
            if current["status"] in (BlindSessionState.SEALED, BlindSessionState.REVEALED):
                raise Problem(409, "rebase_locked", "场次已封齐或已揭盲，不能更换盲样。")
            revealed = model.revealed_observation_ids(conn, dataset["checksum"])
            new_ids, swapped = domain.swap_revealed_panel(
                rows=dataset["rows"], training_ids=list(current["training_ids"]),
                current_blind_ids=list(current["blind_ids"]),
                revealed_observation_ids=revealed,
            )
            if not swapped:
                raise Problem(409, "panel_clean", "当前盲样均未揭盲，无需换样。")
            # The replacement coupons join the shared blind-sample registry so
            # their eventual reveal is visible to every other session.
            rows_by_id = {row["id"]: row for row in dataset["rows"]}
            model.register_samples(
                conn, dataset_id=dataset["id"],
                samples=[
                    {
                        "sample_key": domain.sample_key(dataset["checksum"], identifier),
                        "dataset_checksum": dataset["checksum"],
                        "observation_id": identifier,
                        "features": {field: rows_by_id[identifier][field] for field in FEATURES},
                        "peel_n": rows_by_id[identifier]["peel_n"],
                    }
                    for identifier in new_ids
                ],
            )
            confirmation = model.insert_confirmation(
                conn, session_id=session_id, action="rebase",
                panel_revision=current["panel_revision"], actor_id=actor_id,
                detail={"reason": reason or "", "swapped": swapped},
            )
            history_entry = {
                "seq": confirmation["seq"],
                "confirmed_at": confirmation["confirmed_at"].isoformat(),
                "reason": reason or "",
                "swapped": swapped,
            }
            model.apply_rebase(conn, session_id, new_ids, history_entry)
            audit.record(conn, actor_id, "blind.rebased", session_id, {
                "confirmation_seq": confirmation["seq"], "swapped": swapped,
            })
    except domain.BlindPlanError as error:
        raise Problem(409, "insufficient_unrevealed_samples", str(error)) from None

    return {"session": session_detail(session_id), "swapped": swapped, "reason": reason or ""}


def decision_payload(session_id) -> dict:
    with pool.connection() as conn:
        session = _session_or_404(conn, session_id)
        dataset = dataset_model.retrieve(conn, session["dataset_id"])
        seals = model.list_seals(conn, session_id, revision=session["panel_revision"])
        confirmations = model.list_confirmations(conn, session_id)
        return {
            "session_id": session["id"],
            "code": session["code"],
            "status": session["status"],
            "dataset_id": session["dataset_id"],
            "dataset_sha256": dataset["checksum"] if dataset else None,
            "panel_revision": session["panel_revision"],
            "gain_line": session["gain_line"],
            "gain_rule": domain.protocol_summary()["gain_rule"],
            "training_ids": list(session["training_ids"]),
            "blind_ids": list(session["blind_ids"]),
            "blind_stale": session["blind_stale"],
            "confirmations": [dict(row) for row in confirmations],
            "seals": [_seal_payload(row) for row in seals],
            "evaluation": session["evaluation"],
            "selection": (session["evaluation"] or {}).get("selection"),
        }
