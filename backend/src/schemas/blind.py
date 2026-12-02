"""Request/response contracts for sealed blind evaluation sessions."""
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.domain.blind import ALPHA_MAX, ALPHA_MIN, DEFAULT_GAIN_LINE, MAX_CANDIDATES
from src.enums import BlindSampleState, BlindSessionState


class BlindSessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    code: str | None = Field(default=None, min_length=1, max_length=64,
                             pattern=r"^[A-Za-z0-9._-]+$")
    dataset_id: UUID
    candidate_alphas: list[float] = Field(min_length=1, max_length=MAX_CANDIDATES)
    training_ids: list[str] = Field(min_length=6, max_length=5000)
    blind_ids: list[str] = Field(min_length=1, max_length=5000)
    gain_line: float = Field(default=DEFAULT_GAIN_LINE, ge=-1.0, le=1.0)

    def checked_alphas(self) -> list[float]:
        for alpha in self.candidate_alphas:
            if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
                raise ValueError(f"ridge_alpha must be within [{ALPHA_MIN}, {ALPHA_MAX}].")
        if len({round(a, 9) for a in self.candidate_alphas}) != len(self.candidate_alphas):
            raise ValueError("candidate_alphas must be distinct.")
        return [float(a) for a in self.candidate_alphas]


class RebaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    reason: str = Field(default="", max_length=300)


class BlindSeal(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: UUID
    session_id: UUID
    panel_revision: int
    candidate_index: int
    ridge_alpha: float
    candidate_key: str
    predictions: dict[str, float]
    seal_hash: str
    training_fingerprint: str
    confirmation_seq: int | None
    sealed_by: UUID | None
    sealed_at: datetime
    superseded: bool


class BlindSessionItem(BaseModel):
    id: UUID
    code: str
    dataset_id: UUID
    status: BlindSessionState
    candidate_alphas: list[float]
    gain_line: float
    panel_revision: int
    blind_stale: bool
    stale_from_seq: int | None
    sealed_at: datetime | None
    sealed_seq: int | None
    unblinded_at: datetime | None
    unblind_seq: int | None
    created_at: datetime


class BlindSessionDetail(BlindSessionItem):
    created_by: UUID
    training_ids: list[str]
    blind_ids: list[str]
    panel_history: list[Any]
    evaluation: dict[str, Any] | None
    request_key: str | None
    updated_at: datetime
    seals: list[BlindSeal] = []


class SealResult(BaseModel):
    session: BlindSessionDetail
    sealed: bool
    sealed_count: int
    candidate_count: int
    reused_candidate_indexes: list[int]


class RebaseResult(BaseModel):
    session: BlindSessionDetail
    swapped: list[dict[str, str]]
    reason: str


class BlindSampleItem(BaseModel):
    sample_key: str
    dataset_id: UUID
    observation_id: str
    status: BlindSampleState
    revealed_by: UUID | None
    reveal_seq: int | None
    revealed_at: datetime | None
    first_seen_at: datetime
