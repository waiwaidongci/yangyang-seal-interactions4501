"""Command-line handoff for the sealed blind-session protocol.

Examples (run from backend/ with DATABASE_URL / REDIS_URL / JWT_SECRET set)::

    python -m scripts.blind_review list
    python -m scripts.blind_review create --dataset seal-coupon-p02.csv \\
        --code BS-DEMO-01 --alphas 0.1,0.5,1.0 --blind-count 30 --gain-line 0.05
    python -m scripts.blind_review seal BS-DEMO-01
    python -m scripts.blind_review unblind BS-DEMO-01
    python -m scripts.blind_review readback BS-DEMO-01 --format table
    python -m scripts.blind_review rebase BS-DEMO-01 --reason "shared sample opened"

Session arguments accept either the UUID or the human-readable code.
"""
import argparse
import json
import sys
from uuid import UUID

from src.database import pool
from src.errors import Problem
from src.models import users
from src.schemas.blind import BlindSessionCreate
from src.services import blind as service


def emit(payload, as_table=False):
    if as_table and isinstance(payload, dict) and "seals" in payload and "evaluation" in payload:
        print_table(payload)
        return
    print(json.dumps(payload, default=str, ensure_ascii=False, indent=2))


def print_table(decision: dict) -> None:
    print(f"场 {decision['code']}  [{decision['status']}]  revision={decision['panel_revision']}")
    print(f"数据集 {decision['dataset_id']}  sha256={decision['dataset_sha256'][:16]}…")
    print(f"训练片 {len(decision['training_ids'])} 张；盲样 {len(decision['blind_ids'])} 张；"
          f"原增益线 interaction_gain >= {decision['gain_line']}")
    print("-" * 92)
    print(f"{'#':>2} {'ridge_alpha':>12} {'blind_MAE':>12} {'linear_MAE':>12} "
          f"{'gain':>9} {'过线':>4}  seal")
    evaluation = decision.get("evaluation")
    if not evaluation:
        print("（尚未揭盲：盲样实测与误差未公开；封存依据如下）")
        for seal in decision["seals"]:
            print(f"{seal['candidate_index']:>2} {seal['ridge_alpha']:>12g} "
                  f"{'—':>12} {'—':>12} {'—':>9} {'—':>4}  {seal['seal_hash'][:12]}…")
    else:
        for candidate in evaluation["candidates"]:
            print(f"{candidate['candidate_index']:>2} {candidate['ridge_alpha']:>12g} "
                  f"{candidate['blind_mae_n']:>12.6f} {candidate['linear_mae_n']:>12.6f} "
                  f"{candidate['interaction_gain']:>9.6f} "
                  f"{'是' if candidate['eligible'] else '否':>4}  "
                  f"{decision['seals'][candidate['candidate_index']]['seal_hash'][:12]}…")
        selection = evaluation["selection"]
        print("-" * 92)
        if selection["selected"]:
            chosen = selection["selected"]
            print(f"入选候选：{chosen['candidate_key']}  ridge_alpha={chosen['ridge_alpha']:g} "
                  f"blind_MAE={chosen['blind_mae_n']:.6f} gain={chosen['interaction_gain']:.6f}")
        else:
            print("无候选通过原增益线：本场不选定系数（按 fallback 重开试验）。")
        print(f"裁决顺序：ranking={selection['ranking']}")
    print("-" * 92)
    for confirmation in decision["confirmations"]:
        print(f"  seq={confirmation['seq']:<4} {confirmation['action']:<16} "
              f"rev={confirmation['panel_revision']} "
              f"{confirmation['confirmed_at']}")


def resolve_session(conn, reference: str):
    try:
        session_id = UUID(reference)
    except ValueError:
        row = conn.execute("SELECT id FROM blind_sessions WHERE code=%s", (reference,)).fetchone()
        if row is None:
            raise SystemExit(f"session not found: {reference}")
        return row["id"]
    row = conn.execute("SELECT id FROM blind_sessions WHERE id=%s", (session_id,)).fetchone()
    if row is None:
        raise SystemExit(f"session not found: {reference}")
    return row["id"]


def resolve_dataset(conn, reference: str):
    try:
        dataset_id = UUID(reference)
        row = conn.execute("SELECT id, name, rows FROM datasets WHERE id=%s", (dataset_id,)).fetchone()
    except ValueError:
        row = conn.execute("SELECT id, name, rows FROM datasets WHERE name=%s", (reference,)).fetchone()
    if row is None:
        raise SystemExit(f"dataset not found: {reference}")
    return row


def actor_id(conn, username: str) -> str:
    user = users.by_username(conn, username)
    if user is None:
        raise SystemExit(f"local account '{username}' is missing; run scripts.seed_demo first.")
    return str(user["id"])


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_create_args(args, conn):
    dataset = resolve_dataset(conn, args.dataset)
    rows = dataset["rows"]
    if args.blind_count is not None:
        if args.train_ids or args.blind_ids:
            raise SystemExit("--blind-count cannot be combined with --train-ids/--blind-ids")
        if not (1 <= args.blind_count < len(rows)):
            raise SystemExit("--blind-count must be between 1 and rows-1")
        blind = [row["id"] for row in rows[-args.blind_count:]]
        training = [row["id"] for row in rows[:-args.blind_count]]
    else:
        if not args.train_ids or not args.blind_ids:
            raise SystemExit("provide --blind-count or both --train-ids and --blind-ids")
        training = split_csv(args.train_ids)
        blind = split_csv(args.blind_ids)
    alphas = [float(item) for item in split_csv(args.alphas)]
    return dataset["id"], BlindSessionCreate(
        code=args.code, dataset_id=dataset["id"], candidate_alphas=alphas,
        training_ids=training, blind_ids=blind, gain_line=args.gain_line,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Blind peel-force candidate session handoff.")
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="list sessions")
    list_cmd.add_argument("--limit", type=int, default=30)

    create = sub.add_parser("create", help="pre-register a session")
    create.add_argument("--dataset", required=True, help="dataset UUID or name")
    create.add_argument("--code", default=None)
    create.add_argument("--alphas", required=True, help="comma-separated ridge alphas, e.g. 0.1,0.5,1")
    create.add_argument("--train-ids", default=None, help="comma-separated training coupon ids")
    create.add_argument("--blind-ids", default=None, help="comma-separated blind coupon ids")
    create.add_argument("--blind-count", type=int, default=None,
                        help="convenience: last N rows are the blind panel, the rest train")
    create.add_argument("--gain-line", type=float, default=0.05)
    create.add_argument("--as", dest="actor", default="analyst")
    create.add_argument("--idempotency-key", default=None)

    seal = sub.add_parser("seal", help="seal every candidate prediction")
    seal.add_argument("session")
    seal.add_argument("--as", dest="actor", default="analyst")

    unblind = sub.add_parser("unblind", help="open blind measurements and select")
    unblind.add_argument("session")
    unblind.add_argument("--as", dest="actor", default="reviewer")

    rebase = sub.add_parser("rebase", help="swap revealed samples for fresh ones")
    rebase.add_argument("session")
    rebase.add_argument("--reason", default="")
    rebase.add_argument("--as", dest="actor", default="analyst")

    readback = sub.add_parser("readback", help="read the per-session selection basis")
    readback.add_argument("session")
    readback.add_argument("--format", choices=("json", "table"), default="json")

    samples = sub.add_parser("samples", help="list the shared blind-sample registry")
    samples.add_argument("--state", choices=("sealed", "revealed"), default=None)
    samples.add_argument("--limit", type=int, default=50)

    args = parser.parse_args(argv)
    pool.open(wait=True)
    try:
        with pool.connection() as conn:
            if args.command == "list":
                emit([dict(row) for row in service.list_sessions(None, args.limit, 0)])
                return 0
            if args.command == "samples":
                emit([dict(row) for row in service.list_samples(args.state, args.limit, 0)])
                return 0
            if args.command == "create":
                dataset_id, payload = build_create_args(args, conn)
                actor = actor_id(conn, args.actor)
                result = service.create_session(payload, actor, args.idempotency_key)
                emit(dict(result))
                return 0
            session_id = resolve_session(conn, args.session)
            actor = actor_id(conn, args.actor) if args.command in ("seal", "unblind", "rebase") else None

        if args.command == "seal":
            emit(service.seal_session(session_id, actor))
        elif args.command == "unblind":
            emit(service.unblind_session(session_id, actor))
        elif args.command == "rebase":
            emit(service.rebase_session(session_id, actor, args.reason))
        elif args.command == "readback":
            decision = service.decision_payload(session_id)
            emit(decision, as_table=args.format == "table")
        return 0
    except Problem as error:
        print(json.dumps({"error": error.code, "detail": error.detail}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        pool.close()


if __name__ == "__main__":
    sys.exit(main())
