"""Persistence for blind evaluation sessions, seals and confirmations."""
from uuid import uuid4

from psycopg.types.json import Jsonb

from src.domain.blind import CONFIRMATION_LOCK_KEY

SESSION_SUMMARY = (
    "id, code, dataset_id, created_by, status, candidate_alphas, gain_line, "
    "panel_revision, training_ids, blind_ids, panel_history, blind_stale, "
    "stale_from_seq, stale_session_id, sealed_at, sealed_seq, unblinded_at, "
    "unblind_seq, evaluation, request_key, created_at, updated_at"
)


def lock_confirmation_order(conn) -> None:
    """Serialize all confirmation critical sections cluster-wide (per database).

    Concurrent 封存/揭盲 transactions queue on this advisory lock; the
    identity sequence in blind_confirmations then records the confirmed order.
    """
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (CONFIRMATION_LOCK_KEY,))


def insert_session(conn, *, code, dataset_id, actor_id, alphas, gain_line,
                   training_ids, blind_ids, request_key):
    return conn.execute(
        f"""INSERT INTO blind_sessions
            (id, code, dataset_id, created_by, status, candidate_alphas, gain_line,
             training_ids, blind_ids, request_key)
        VALUES (%s,%s,%s,%s,'registered',%s,%s,%s,%s,%s)
        ON CONFLICT (created_by, request_key) DO NOTHING RETURNING {SESSION_SUMMARY}""",
        (uuid4(), code, dataset_id, actor_id, Jsonb(alphas), gain_line,
         Jsonb(training_ids), Jsonb(blind_ids), request_key),
    ).fetchone()


def by_request_key(conn, actor_id, request_key):
    return conn.execute(
        f"SELECT {SESSION_SUMMARY} FROM blind_sessions WHERE created_by=%s AND request_key=%s",
        (actor_id, request_key),
    ).fetchone()


def retrieve_session(conn, session_id, lock=False):
    statement = f"SELECT {SESSION_SUMMARY} FROM blind_sessions WHERE id=%s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (session_id,)).fetchone()


def retrieve_by_code(conn, code):
    return conn.execute(f"SELECT {SESSION_SUMMARY} FROM blind_sessions WHERE code=%s", (code,)).fetchone()


def list_sessions(conn, status, limit, offset):
    if status is None:
        query = f"SELECT {SESSION_SUMMARY} FROM blind_sessions ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s"
        args = (limit, offset)
    else:
        query = (f"SELECT {SESSION_SUMMARY} FROM blind_sessions WHERE status=%s "
                 f"ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s")
        args = (status, limit, offset)
    return conn.execute(query, args).fetchall()


def touch_status(conn, session_id, status):
    conn.execute(
        "UPDATE blind_sessions SET status=%s, updated_at=now() WHERE id=%s AND status IN ('registered','sealing')",
        (status, session_id),
    )


def register_samples(conn, *, dataset_id, samples):
    """Upsert the shared blind-sample registry; first registration wins."""
    for sample in samples:
        conn.execute(
            """INSERT INTO blind_samples
                   (sample_key, dataset_id, dataset_checksum, observation_id, features, peel_n)
            VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (sample_key) DO NOTHING""",
            (sample["sample_key"], dataset_id, sample["dataset_checksum"],
             sample["observation_id"], Jsonb(sample["features"]), sample["peel_n"]),
        )


def revealed_observation_ids(conn, dataset_checksum: str) -> set[str]:
    rows = conn.execute(
        "SELECT observation_id FROM blind_samples WHERE dataset_checksum=%s AND status='revealed'",
        (dataset_checksum,),
    ).fetchall()
    return {row["observation_id"] for row in rows}


def list_samples(conn, status, limit, offset):
    if status is None:
        query = """SELECT sample_key, dataset_id, observation_id, status, revealed_by,
                          reveal_seq, revealed_at, first_seen_at
                   FROM blind_samples ORDER BY first_seen_at DESC, sample_key LIMIT %s OFFSET %s"""
        args = (limit, offset)
    else:
        query = """SELECT sample_key, dataset_id, observation_id, status, revealed_by,
                          reveal_seq, revealed_at, first_seen_at
                   FROM blind_samples WHERE status=%s
                   ORDER BY first_seen_at DESC, sample_key LIMIT %s OFFSET %s"""
        args = (status, limit, offset)
    return conn.execute(query, args).fetchall()


def insert_confirmation(conn, *, session_id, action, panel_revision, actor_id,
                        candidate_index=None, detail=None):
    row = conn.execute(
        """INSERT INTO blind_confirmations
               (session_id, action, panel_revision, candidate_index, actor_id, detail)
        VALUES (%s,%s,%s,%s,%s,%s) RETURNING seq, confirmed_at""",
        (session_id, action, panel_revision, candidate_index, actor_id, Jsonb(detail or {})),
    ).fetchone()
    return row


def list_confirmations(conn, session_id):
    return conn.execute(
        """SELECT seq, session_id, action, panel_revision, candidate_index, actor_id,
                  detail, confirmed_at
           FROM blind_confirmations WHERE session_id=%s ORDER BY seq""",
        (session_id,),
    ).fetchall()


def seal_for_candidate(conn, session_id, revision, candidate_index):
    return conn.execute(
        """SELECT id, session_id, panel_revision, candidate_index, alpha, candidate_key,
                  predictions, seal_hash, training_fingerprint, confirmation_seq,
                  sealed_by, sealed_at, superseded
           FROM blind_candidate_seals
           WHERE session_id=%s AND panel_revision=%s AND candidate_index=%s""",
        (session_id, revision, candidate_index),
    ).fetchone()


def insert_seal(conn, *, session_id, revision, candidate_index, alpha, candidate_key,
                predictions, seal_hash, training_fingerprint, confirmation_seq, actor_id):
    return conn.execute(
        """INSERT INTO blind_candidate_seals
               (id, session_id, panel_revision, candidate_index, alpha, candidate_key,
                predictions, seal_hash, training_fingerprint, confirmation_seq, sealed_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (session_id, panel_revision, candidate_index) DO NOTHING
        RETURNING id, session_id, panel_revision, candidate_index, alpha, candidate_key,
                  predictions, seal_hash, training_fingerprint, confirmation_seq,
                  sealed_by, sealed_at, superseded""",
        (uuid4(), session_id, revision, candidate_index, alpha, candidate_key,
         Jsonb(predictions), seal_hash, training_fingerprint, confirmation_seq, actor_id),
    ).fetchone()


def list_seals(conn, session_id, revision=None, include_superseded=False):
    sql = """SELECT id, session_id, panel_revision, candidate_index, alpha, candidate_key,
                    predictions, seal_hash, training_fingerprint, confirmation_seq,
                    sealed_by, sealed_at, superseded
             FROM blind_candidate_seals WHERE session_id=%s"""
    args = [session_id]
    if revision is not None:
        sql += " AND panel_revision=%s"
        args.append(revision)
    if not include_superseded:
        sql += " AND superseded=false"
    sql += " ORDER BY panel_revision, candidate_index"
    return conn.execute(sql, args).fetchall()


def count_current_seals(conn, session_id, revision):
    return conn.execute(
        """SELECT count(*) AS n FROM blind_candidate_seals
           WHERE session_id=%s AND panel_revision=%s AND superseded=false""",
        (session_id, revision),
    ).fetchone()["n"]


def mark_session_sealed(conn, session_id, seq):
    conn.execute(
        """UPDATE blind_sessions
           SET status='sealed', sealed_at=now(), sealed_seq=%s, updated_at=now()
           WHERE id=%s AND status IN ('registered','sealing')""",
        (seq, session_id),
    )


def reveal_samples(conn, sample_keys, session_id, seq):
    return conn.execute(
        """UPDATE blind_samples SET status='revealed', revealed_by=%s, reveal_seq=%s,
               revealed_at=now()
           WHERE sample_key = ANY(%s) AND status='sealed'
           RETURNING sample_key""",
        (session_id, seq, list(sample_keys)),
    ).fetchall()


def mark_open_sessions_stale(conn, *, revealed_by_checksum, unblind_seq, source_session_id):
    """Mark every not-fully-sealed session whose current panel touches a
    newly opened sample.  Sealed/revealed sessions are never touched.

    ``revealed_by_checksum`` maps a dataset SHA-256 to the observation ids
    opened by this unblind action in that dataset's coupon identity space.
    """
    affected = []
    sessions = conn.execute(
        """SELECT s.id, s.code, s.dataset_id, s.panel_revision, s.blind_ids, s.status,
                  d.checksum AS dataset_checksum
           FROM blind_sessions s JOIN datasets d ON d.id = s.dataset_id
           WHERE s.status IN ('registered','sealing') AND s.id <> %s""",
        (source_session_id,),
    ).fetchall()
    for session in sessions:
        opened = revealed_by_checksum.get(session["dataset_checksum"])
        if not opened:
            continue
        panel = set(session["blind_ids"])
        hit = sorted(panel & opened)
        if hit:
            conn.execute(
                """UPDATE blind_sessions
                   SET blind_stale=true, stale_from_seq=%s, stale_session_id=%s, updated_at=now()
                   WHERE id=%s AND status IN ('registered','sealing')""",
                (unblind_seq, source_session_id, session["id"]),
            )
            affected.append({"session_id": session["id"], "code": session["code"], "revealed_ids": hit})
    return affected


def apply_reveal(conn, session_id, evaluation, seq):
    conn.execute(
        """UPDATE blind_sessions
           SET status='revealed', evaluation=%s, unblinded_at=now(), unblind_seq=%s,
               updated_at=now()
           WHERE id=%s""",
        (Jsonb(evaluation), seq, session_id),
    )


def apply_rebase(conn, session_id, new_blind_ids, history_entry):
    conn.execute(
        """UPDATE blind_sessions
           SET blind_ids=%s, panel_revision=panel_revision + 1, blind_stale=false,
               stale_from_seq=NULL, stale_session_id=NULL, status='registered',
               panel_history=panel_history || %s::jsonb, updated_at=now()
           WHERE id=%s""",
        (Jsonb(new_blind_ids), Jsonb([history_entry]), session_id),
    )
    # The session row already advanced to the new revision; supersede seals
    # belonging to the previous revision.
    conn.execute(
        """UPDATE blind_candidate_seals SET superseded=true
           WHERE session_id=%s AND panel_revision = (
               SELECT panel_revision - 1 FROM blind_sessions WHERE id=%s
           )""",
        (session_id, session_id),
    )
