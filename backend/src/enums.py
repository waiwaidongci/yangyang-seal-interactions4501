from enum import StrEnum


class Role(StrEnum):
    ANALYST = "analyst"
    REVIEWER = "reviewer"
    READER = "reader"


class RunState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Verdict(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class BlindSessionState(StrEnum):
    REGISTERED = "registered"   # 场次已预定候选与分组，尚无封齐预测
    SEALING = "sealing"          # 已有候选完成封存，尚未全部封齐
    SEALED = "sealed"            # 全部候选预测封齐，盲样实测尚未公开
    REVEALED = "revealed"        # 已揭盲并完成按增益线筛选


class BlindAction(StrEnum):
    CREATED = "session_created"
    CANDIDATE_SEAL = "candidate_seal"
    SESSION_SEALED = "session_sealed"
    UNBLIND = "unblind"
    REBASE = "rebase"


class BlindSampleState(StrEnum):
    SEALED = "sealed"
    REVEALED = "revealed"
