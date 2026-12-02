"""Black-box HTTP tests for the blind protocol endpoints.

Drives the real FastAPI app through ASGI (no network port, no lifespan; the
session-scoped ``db_pool`` fixture has already opened storage).
"""
import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from src.app import app
from src.domain.fixture import sample_rows
from src.models import users
from src.security import issue_token, password_digest

BASE = "http://test"


def _run(coro):
    return asyncio.run(coro)


async def _request(method, path, token=None, json_body=None, headers=None, content=None,
                   content_type=None):
    transport = httpx.ASGITransport(app=app)
    merged_headers = dict(headers or {})
    if token:
        merged_headers["Authorization"] = f"Bearer {token}"
    if content_type:
        merged_headers["Content-Type"] = content_type
    async with httpx.AsyncClient(transport=transport, base_url=BASE) as client:
        return await client.request(
            method, path, json=json_body, content=content, headers=merged_headers,
        )


@pytest.fixture()
def accounts(db_pool):
    password = "Api-Blind-Pass-2026!"
    created = {}
    with db_pool.connection() as conn:
        for role in ("analyst", "reviewer", "reader"):
            username = f"api-blind-{role}-{uuid4().hex[:8]}"
            users.insert(conn, username, role, password_digest(password))
            user = users.by_username(conn, username)
            created[role] = {
                "id": str(user["id"]), "username": username, "password": password,
                "token": issue_token(str(user["id"])),
            }
    return created


def _dataset_payload(name):
    return {"name": name, "rows": sample_rows()}


def test_blind_endpoints_require_authentication():
    response = _run(_request("GET", "/api/blind-sessions"))
    assert response.status_code == 401
    assert response.json()["code"] == "unauthenticated"


def test_login_then_full_http_workflow(accounts):
    analyst = accounts["analyst"]
    reviewer = accounts["reviewer"]
    reader = accounts["reader"]

    # Real login exercises JWT + Redis quota wiring.
    login = _run(_request(
        "POST", "/api/auth/login",
        json_body={"username": analyst["username"], "password": analyst["password"]},
    ))
    assert login.status_code == 200, login.text
    analyst_token = login.json()["access_token"]

    dataset_name = f"api-blind-ds-{uuid4().hex[:10]}.csv"
    created_ds = _run(_request("POST", "/api/seal-coupons", token=analyst_token,
                              json_body=_dataset_payload(dataset_name)))
    assert created_ds.status_code == 201, created_ds.text
    dataset_id = created_ds.json()["id"]
    ids = [row["id"] for row in sample_rows()]

    code = f"API-BS-{uuid4().hex[:8]}"
    session_body = {
        "code": code,
        "dataset_id": dataset_id,
        "candidate_alphas": [0.1, 0.5, 1.0],
        "training_ids": ids[:120],
        "blind_ids": ids[120:150],
        "gain_line": 0.05,
    }
    created = _run(_request("POST", "/api/blind-sessions", token=analyst_token,
                            json_body=session_body,
                            headers={"Idempotency-Key": f"key-{uuid4().hex}"}))
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    assert created.json()["status"] == "registered"

    decision_before = _run(_request("GET", f"/api/blind-sessions/{session_id}/decision",
                                    token=analyst_token))
    assert decision_before.status_code == 200
    body = decision_before.json()
    assert body["status"] == "registered"
    assert body["evaluation"] is None
    assert body["seals"] == []
    assert "peel_n" not in json.dumps(body, default=str)

    # Reader cannot seal; analyst can.
    forbidden = _run(_request("POST", f"/api/blind-sessions/{session_id}/seal",
                              token=reader["token"]))
    assert forbidden.status_code == 403

    sealed = _run(_request("POST", f"/api/blind-sessions/{session_id}/seal",
                           token=analyst_token))
    assert sealed.status_code == 200, sealed.text
    seal_body = sealed.json()
    assert seal_body["sealed"] is True
    assert seal_body["sealed_count"] == 3
    assert {s["ridge_alpha"] for s in seal_body["session"]["seals"]} == {0.1, 0.5, 1.0}

    # Analyst cannot unblind (reviewer gate); reviewer can.
    analyst_unblind = _run(_request("POST", f"/api/blind-sessions/{session_id}/unblind",
                                     token=analyst_token))
    assert analyst_unblind.status_code == 403
    unblinded = _run(_request("POST", f"/api/blind-sessions/{session_id}/unblind",
                              token=reviewer["token"]))
    assert unblinded.status_code == 200, unblinded.text
    decision = unblinded.json()
    assert decision["status"] == "revealed"
    selection = decision["selection"]
    assert selection["outcome"] == "selected"
    assert selection["gain_line"] == 0.05
    winner = selection["selected"]
    eligible = [c for c in decision["evaluation"]["candidates"] if c["eligible"]]
    expected = min(eligible, key=lambda c: (c["blind_mae_n"], c["ridge_alpha"], c["candidate_index"]))
    assert winner["candidate_key"] == expected["candidate_key"]

    # Readback is available to the reader role and lists the confirmation order.
    readback = _run(_request("GET", f"/api/blind-sessions/{session_id}/decision",
                             token=reader["token"]))
    assert readback.status_code == 200
    actions = [c["action"] for c in readback.json()["confirmations"]]
    assert actions[-1] == "unblind"

    listing = _run(_request("GET", "/api/blind-sessions?state=revealed&limit=100",
                             token=reader["token"]))
    assert listing.status_code == 200
    assert any(item["code"] == code for item in listing.json())

    samples = _run(_request("GET", "/api/blind-samples?state=revealed&limit=200",
                            token=reader["token"]))
    assert samples.status_code == 200
    observed = {item["observation_id"] for item in samples.json()}
    assert set(ids[120:150]) <= observed

    workflow = _run(_request("GET", "/api/workflow"))
    assert workflow.status_code == 200
    assert workflow.json()["blind_protocol"]["default_gain_line"] == 0.05


def test_idempotency_key_replay_returns_same_session(accounts):
    analyst = accounts["analyst"]
    dataset_name = f"api-blind-idem-{uuid4().hex[:10]}.csv"
    dataset_id = _run(_request("POST", "/api/seal-coupons", token=analyst["token"],
                               json_body=_dataset_payload(dataset_name))).json()["id"]
    ids = [row["id"] for row in sample_rows()]
    key = f"idem-{uuid4().hex}"
    body = {
        "code": f"API-IDEM-{uuid4().hex[:8]}", "dataset_id": dataset_id,
        "candidate_alphas": [0.5], "training_ids": ids[:120], "blind_ids": ids[120:140],
    }
    first = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                          json_body=body, headers={"Idempotency-Key": key}))
    assert first.status_code == 201, first.text
    second = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                           json_body=body, headers={"Idempotency-Key": key}))
    assert second.status_code == 201, second.text
    assert second.json()["id"] == first.json()["id"]

    conflict = dict(body, candidate_alphas=[0.2])
    clash = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                          json_body=conflict, headers={"Idempotency-Key": key}))
    assert clash.status_code == 409
    assert clash.json()["code"] == "request_key_conflict"


def test_plan_validation_errors(accounts):
    analyst = accounts["analyst"]
    dataset_name = f"api-blind-bad-{uuid4().hex[:10]}.csv"
    dataset_id = _run(_request("POST", "/api/seal-coupons", token=analyst["token"],
                               json_body=_dataset_payload(dataset_name))).json()["id"]
    ids = [row["id"] for row in sample_rows()]

    overlap = {
        "code": f"API-BAD-{uuid4().hex[:8]}", "dataset_id": dataset_id,
        "candidate_alphas": [0.5], "training_ids": ids[:120],
        "blind_ids": ids[115:125],
    }
    response = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                             json_body=overlap))
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_blind_plan"

    duplicate = {
        "code": f"API-BAD-{uuid4().hex[:8]}", "dataset_id": dataset_id,
        "candidate_alphas": [0.5, 0.5], "training_ids": ids[:120], "blind_ids": ids[120:140],
    }
    response = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                             json_body=duplicate))
    assert response.status_code == 422

    missing_dataset = {
        "code": f"API-BAD-{uuid4().hex[:8]}", "dataset_id": str(uuid4()),
        "candidate_alphas": [0.5], "training_ids": ids[:120], "blind_ids": ids[120:140],
    }
    response = _run(_request("POST", "/api/blind-sessions", token=analyst["token"],
                             json_body=missing_dataset))
    assert response.status_code == 404
    assert response.json()["code"] == "dataset_missing"
