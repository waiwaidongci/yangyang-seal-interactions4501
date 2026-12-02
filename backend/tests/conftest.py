"""Pytest configuration: make the backend package importable and provide
optional live-PostgreSQL/Redis fixtures.  DB/API tests skip cleanly when the
services are unavailable (the pure domain tests always run)."""
import sys
from pathlib import Path
from uuid import uuid4

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(scope="session")
def db_pool():
    from src.database import pool, migrate

    try:
        pool.open(wait=True)
        with pool.connection() as conn:
            conn.execute("SELECT 1").fetchone()
        migrate()
    except Exception as error:  # noqa: BLE001
        pool.close()
        pytest.skip(f"PostgreSQL is not available: {error}")
    yield pool
    pool.close()


@pytest.fixture(scope="session")
def redis_up():
    from src.cache import client

    try:
        client.ping()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"Redis is not available: {error}")
    return client


@pytest.fixture()
def actors(db_pool):
    """Create dedicated test accounts so tests do not depend on demo seed."""
    from src.database import pool
    from src.models import users
    from src.security import password_digest

    password = "Blind-Test-Pass-2026!"
    accounts = {}
    with pool.connection() as conn:
        for role in ("analyst", "reviewer", "reader"):
            username = f"blind-test-{role}"
            if users.by_username(conn, username) is None:
                users.insert(conn, username, role, password_digest(password))
            accounts[role] = {"user": users.by_username(conn, username), "password": password}
    return accounts


@pytest.fixture()
def demo_dataset(db_pool, actors):
    """Ingest a deterministic 180-row fixture under a unique name.

    A tiny per-fixture peel offset gives the batch its own SHA-256 so the
    global blind-sample registry (keyed by content checksum) cannot leak
    reveal state between tests.
    """
    from src.schemas.datasets import DatasetInput
    from src.services import datasets as dataset_service
    from src.domain.fixture import sample_rows

    salt = (uuid4().int % 997) / 1000.0 + 0.01
    rows = [{**row, "peel_n": round(row["peel_n"] + salt, 6)} for row in sample_rows()]
    name = f"blind-test-{uuid4().hex[:12]}.csv"
    payload = DatasetInput(name=name, rows=rows)
    item = dataset_service.ingest(payload, actors["analyst"]["user"]["id"])
    return {"id": item["id"], "name": name, "checksum": item["checksum"], "rows": rows, "salt": salt}
