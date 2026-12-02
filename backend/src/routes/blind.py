"""HTTP surface for the sealed blind-session protocol."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query

from src.cache import write_allowed
from src.domain.blind import BLIND_SAMPLE_RESOURCE, BLIND_RESOURCE
from src.enums import BlindSampleState, BlindSessionState, Role
from src.errors import Problem
from src.principal import current_user, require
from src.schemas.blind import (
    BlindSampleItem,
    BlindSessionCreate,
    BlindSessionDetail,
    BlindSessionItem,
    RebaseInput,
    RebaseResult,
    SealResult,
)
from src.services import blind as blind_service

router = APIRouter(tags=["Blind sealed evaluation"])

SessionId = Annotated[UUID, "Blind session id"]


@router.post(f"/{BLIND_RESOURCE}", response_model=BlindSessionItem, status_code=201)
def create_session(
    data: BlindSessionCreate,
    key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)] = None,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"blind-create:{user['id']}", 20):
        raise Problem(429, "blind_limited", "Blind session quota reached.")
    return blind_service.create_session(data, user["id"], key)


@router.get(f"/{BLIND_RESOURCE}", response_model=list[BlindSessionItem])
def list_sessions(
    state: BlindSessionState | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return blind_service.list_sessions(state, limit, offset)


@router.get(f"/{BLIND_RESOURCE}/{{session_id}}", response_model=BlindSessionDetail)
def session_detail(session_id: SessionId, _user=Depends(current_user)):
    return blind_service.session_detail(session_id)


@router.post(f"/{BLIND_RESOURCE}/{{session_id}}/seal", response_model=SealResult)
def seal_session(
    session_id: SessionId,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"blind-seal:{user['id']}", 60):
        raise Problem(429, "blind_limited", "Sealing quota reached.")
    return blind_service.seal_session(session_id, user["id"])


@router.post(f"/{BLIND_RESOURCE}/{{session_id}}/unblind")
def unblind_session(
    session_id: SessionId,
    user=Depends(require(Role.REVIEWER)),
):
    if not write_allowed(f"blind-unblind:{user['id']}", 30):
        raise Problem(429, "blind_limited", "Unblind quota reached.")
    return blind_service.unblind_session(session_id, user["id"])


@router.post(f"/{BLIND_RESOURCE}/{{session_id}}/rebase", response_model=RebaseResult)
def rebase_session(
    session_id: SessionId,
    data: RebaseInput,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"blind-rebase:{user['id']}", 30):
        raise Problem(429, "blind_limited", "Rebase quota reached.")
    return blind_service.rebase_session(session_id, user["id"], data.reason)


@router.get(f"/{BLIND_RESOURCE}/{{session_id}}/decision")
def session_decision(session_id: SessionId, _user=Depends(current_user)):
    """按场回读评选依据：分组、封存哈希、确认顺序、逐候选误差与入选理由。"""
    return blind_service.decision_payload(session_id)


@router.get(f"/{BLIND_SAMPLE_RESOURCE}", response_model=list[BlindSampleItem])
def list_blind_samples(
    state: BlindSampleState | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return blind_service.list_samples(state, limit, offset)
