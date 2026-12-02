"""Sealed blind-panel evaluation for pre-registered ridge coefficients.

The peel-force model keeps being re-tuned on the same reserved coupons, which
"cooks" the hold-out.  A blind session therefore freezes, before any blind
measurement is disclosed:

* the ordered candidate ridge coefficients (``candidate_alphas``);
* one shared training slice (``training_ids``) and one shared blind panel
  (``blind_ids``) for every candidate, the two groups disjoint;
* each candidate's predictions on the blind panel, committed as a seal
  digest.

Only once every candidate is sealed may the blind measured values be opened.
After unblinding, a candidate is admissible when its interaction gain clears
the *original* team gain line (``decision.RULE`` threshold by default); the
winner is the admissible candidate with the lowest blind MAE.

The functions here are pure apart from scikit-learn and never touch the
database, so the protocol rules can be unit-tested without PostgreSQL.
"""
import hashlib
import json

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.domain.algorithm import FEATURES
from src.domain.decision import RULE as ORIGINAL_GAIN_RULE
from src.domain.numeric import number, matrix

BLIND_RESOURCE = "blind-sessions"
BLIND_SAMPLE_RESOURCE = "blind-samples"
DEFAULT_GAIN_LINE = float(ORIGINAL_GAIN_RULE["threshold"])  # 0.05, the original handoff line
GAIN_METRIC = ORIGINAL_GAIN_RULE["metric"]                 # interaction_gain
GAIN_OPERATOR = ORIGINAL_GAIN_RULE["operator"]             # >=

MAX_CANDIDATES = 12
MIN_TRAINING_ROWS = 6
MIN_BLIND_ROWS = 1
ALPHA_MIN = 0.01
ALPHA_MAX = 20.0

# Single advisory lock serialising the confirmation critical sections
# (candidate seal completion, session seal completion, unblind, rebase) so
# that concurrent 封存/揭盲 are adjudicated in confirmed (commit) order.
CONFIRMATION_LOCK_KEY = 72910453


class BlindPlanError(ValueError):
    """The pre-registered partition or candidate list violates the protocol."""


def candidate_key(alpha: float, index: int) -> str:
    """Stable, human-readable identity for a pre-registered candidate."""
    return f"c{index + 1:02d}_a{alpha:g}"


def sample_key(dataset_checksum: str, observation_id: str) -> str:
    """Global identity of a physical coupon across sessions/datasets."""
    return hashlib.sha256(f"{dataset_checksum}|{observation_id}".encode("utf-8")).hexdigest()


def canonical_digest(payload: dict) -> str:
    """SHA-256 over the canonical JSON encoding of a seal payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seal_digest(*, session_id: str, panel_revision: int, candidate_index: int, alpha: float,
                dataset_checksum: str, training_ids: list[str], blind_ids: list[str],
                predictions: dict[str, float]) -> str:
    return canonical_digest({
        "protocol": "yangyang-blind-seal-v1",
        "session_id": str(session_id),
        "panel_revision": panel_revision,
        "candidate_index": candidate_index,
        "candidate_key": candidate_key(alpha, candidate_index),
        "ridge_alpha": alpha,
        "dataset_sha256": dataset_checksum,
        "training_ids": list(training_ids),
        "blind_ids": list(blind_ids),
        "predictions": {bid: float(predictions[bid]) for bid in blind_ids},
    })


def validate_plan(rows: list[dict], training_ids: list[str], blind_ids: list[str],
                   candidate_alphas: list[float], gain_line: float) -> dict:
    """Validate the pre-registered plan and return index maps.

    Raises :class:`BlindPlanError` (mapped to HTTP 422 by the service layer).
    """
    if not candidate_alphas or len(candidate_alphas) > MAX_CANDIDATES:
        raise BlindPlanError(f"candidate_alphas must contain 1..{MAX_CANDIDATES} coefficients.")
    normalized_alphas = []
    seen_alphas = set()
    for index, alpha in enumerate(candidate_alphas):
        try:
            value = float(alpha)
        except (TypeError, ValueError) as error:
            raise BlindPlanError(f"candidate #{index + 1} is not numeric.") from error
        if not (ALPHA_MIN <= value <= ALPHA_MAX) or value != value or value in (float("inf"), float("-inf")):
            raise BlindPlanError(
                f"ridge_alpha for candidate #{index + 1} must be within [{ALPHA_MIN}, {ALPHA_MAX}]."
            )
        if value in seen_alphas:
            raise BlindPlanError(f"duplicate ridge_alpha {value:g}; candidates must be distinct.")
        seen_alphas.add(value)
        normalized_alphas.append(value)

    try:
        line = float(gain_line)
    except (TypeError, ValueError) as error:
        raise BlindPlanError("gain_line must be numeric.") from error
    if not (-1.0 <= line <= 1.0) or line != line:
        raise BlindPlanError("gain_line must be within [-1, 1].")

    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise BlindPlanError("Observation IDs must be unique within the dataset.")

    def check_ids(ids, label, minimum):
        if not isinstance(ids, list) or len(ids) < minimum:
            raise BlindPlanError(f"{label} requires at least {minimum} coupon(s).")
        if len(set(ids)) != len(ids):
            raise BlindPlanError(f"{label} contains duplicate observation IDs.")
        missing = [identifier for identifier in ids if identifier not in by_id]
        if missing:
            raise BlindPlanError(f"{label} references unknown observation id(s): {', '.join(missing[:5])}.")
        return ids

    training = check_ids(training_ids, "training_ids", MIN_TRAINING_ROWS)
    blind = check_ids(blind_ids, "blind_ids", MIN_BLIND_ROWS)
    overlap = sorted(set(training) & set(blind))
    if overlap:
        raise BlindPlanError(f"training and blind groups must not overlap: {', '.join(overlap[:5])}.")

    return {
        "rows_by_id": by_id,
        "training_ids": training,
        "blind_ids": blind,
        "candidate_alphas": normalized_alphas,
        "gain_line": line,
    }


def _fit_interaction(rows_by_id, training_ids, alpha):
    train_rows = [rows_by_id[identifier] for identifier in training_ids]
    features = matrix(train_rows, FEATURES)
    target = matrix(train_rows, ["peel_n"]).ravel()
    transform = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    model = make_pipeline(StandardScaler(), transform, Ridge(alpha=alpha))
    model.fit(features, target)
    return model, transform


def predict_blind(rows_by_id: dict, training_ids: list[str], blind_ids: list[str], alpha: float) -> dict[str, float]:
    """Fit one pre-registered candidate on the shared training slice and
    predict the shared blind panel using features only (never blind targets).
    """
    model, _transform = _fit_interaction(rows_by_id, training_ids, alpha)
    blind_features = matrix([rows_by_id[identifier] for identifier in blind_ids], FEATURES)
    estimates = model.predict(blind_features)
    return {identifier: number(estimate) for identifier, estimate in zip(blind_ids, estimates)}


def _linear_baseline_mae(rows_by_id, training_ids, blind_ids, alpha) -> float:
    train_rows = [rows_by_id[identifier] for identifier in training_ids]
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(matrix(train_rows, FEATURES), matrix(train_rows, ["peel_n"]).ravel())
    blind_features = matrix([rows_by_id[identifier] for identifier in blind_ids], FEATURES)
    actual = matrix([rows_by_id[identifier] for identifier in blind_ids], ["peel_n"]).ravel()
    return float(mean_absolute_error(actual, model.predict(blind_features)))


def evaluate_candidate(*, candidate_index: int, alpha: float, seal_predictions: dict[str, float],
                       rows_by_id: dict, training_ids: list[str], blind_ids: list[str],
                       gain_line: float) -> dict:
    """Score a sealed candidate against the now-disclosed blind measurements.

    The selection error is computed from the *sealed* predictions; the linear
    baseline is refit deterministically from the shared training slice to
    derive the interaction gain on the blind panel.
    """
    actual = [float(rows_by_id[identifier]["peel_n"]) for identifier in blind_ids]
    sealed = [float(seal_predictions[identifier]) for identifier in blind_ids]
    interaction_mae_raw = float(mean_absolute_error(actual, sealed))
    linear_mae_raw = _linear_baseline_mae(rows_by_id, training_ids, blind_ids, alpha)
    gain_raw = (linear_mae_raw - interaction_mae_raw) / max(linear_mae_raw, 1e-9)

    interaction_mae = number(interaction_mae_raw)
    linear_mae = number(linear_mae_raw)
    gain = number(gain_raw)
    eligible = gain >= gain_line

    records = [
        {
            "id": identifier,
            "actual_peel_n": number(actual_value),
            "estimated_peel_n": float(seal_predictions[identifier]),
            "abs_error_n": number(abs(actual_value - float(seal_predictions[identifier]))),
        }
        for identifier, actual_value in zip(blind_ids, actual)
    ]
    return {
        "candidate_index": candidate_index,
        "candidate_key": candidate_key(alpha, candidate_index),
        "ridge_alpha": alpha,
        "blind_mae_n": interaction_mae,
        "linear_mae_n": linear_mae,
        "interaction_gain": gain,
        "gain_line": gain_line,
        "eligible": eligible,
        "records": records,
    }


def select_winner(candidate_results: list[dict], gain_line: float) -> dict:
    """Apply the original gain line and pick the lowest-error admissible
    candidate.  Tie breaks are deterministic: MAE, ridge alpha, then the
    pre-registered order.
    """
    admissible = [result for result in candidate_results if result["eligible"]]
    ranked = sorted(
        admissible,
        key=lambda result: (
            result["blind_mae_n"],
            result["ridge_alpha"],
            result["candidate_index"],
        ),
    )
    winner = ranked[0] if ranked else None
    return {
        "metric": GAIN_METRIC,
        "operator": GAIN_OPERATOR,
        "gain_line": gain_line,
        "line_source": "original_team_handoff_rule",
        "threshold_rule": {**ORIGINAL_GAIN_RULE},
        "selection_metric": "blind_mae_n",
        "selection": "minimum blind MAE among candidates clearing the original gain line",
        "tie_break": ["blind_mae_n", "ridge_alpha", "preregistered_candidate_index"],
        "candidate_count": len(candidate_results),
        "eligible_count": len(admissible),
        "ranking": [result["candidate_key"] for result in ranked],
        "selected": (
            {
                "candidate_index": winner["candidate_index"],
                "candidate_key": winner["candidate_key"],
                "ridge_alpha": winner["ridge_alpha"],
                "blind_mae_n": winner["blind_mae_n"],
                "interaction_gain": winner["interaction_gain"],
            }
            if winner is not None
            else None
        ),
        "outcome": "selected" if winner is not None else "no_candidate_passes_gain_line",
    }


def evaluate_session(*, rows: list[dict], dataset_checksum: str, training_ids: list[str],
                      blind_ids: list[str], seals: list[dict], gain_line: float) -> dict:
    """Build the full post-unblinding basis for one session.

    ``seals`` are current-revision seal rows carrying ``candidate_index``,
    ``ridge_alpha`` and ``predictions``.
    """
    rows_by_id = {row["id"]: row for row in rows}
    results = []
    for seal in sorted(seals, key=lambda item: item["candidate_index"]):
        results.append(evaluate_candidate(
            candidate_index=seal["candidate_index"],
            alpha=float(seal["ridge_alpha"]),
            seal_predictions=seal["predictions"],
            rows_by_id=rows_by_id,
            training_ids=training_ids,
            blind_ids=blind_ids,
            gain_line=gain_line,
        ))
    selection = select_winner(results, gain_line)
    return {
        "dataset_sha256": dataset_checksum,
        "training_count": len(training_ids),
        "blind_count": len(blind_ids),
        "blind_actuals": {
            identifier: number(rows_by_id[identifier]["peel_n"]) for identifier in blind_ids
        },
        "candidates": results,
        "selection": selection,
    }


def swap_revealed_panel(*, rows: list[dict], training_ids: list[str], current_blind_ids: list[str],
                        revealed_observation_ids: set[str]) -> tuple[list[str], list[dict]]:
    """Replace every panel coupon whose measurement has already been opened
    with a deterministic, never-revealed coupon from the same dataset.

    Returns the new ordered blind id list and the replacement manifest.  Raises
    :class:`BlindPlanError` when the dataset cannot supply enough fresh
    coupons.
    """
    revealed = set(revealed_observation_ids)
    training = set(training_ids)
    current = list(current_blind_ids)
    current_set = set(current)
    fresh_pool = [
        row["id"] for row in rows
        if row["id"] not in training and row["id"] not in current_set and row["id"] not in revealed
    ]
    pool_iter = iter(fresh_pool)
    new_ids: list[str] = []
    swapped: list[dict] = []
    for identifier in current:
        if identifier in revealed:
            replacement = next(pool_iter, None)
            if replacement is None:
                raise BlindPlanError(
                    "Not enough unrevealed coupons in this dataset to replace the opened blind samples."
                )
            new_ids.append(replacement)
            swapped.append({"observation_id": identifier, "replacement_id": replacement})
        else:
            new_ids.append(identifier)
    return new_ids, swapped


def protocol_summary() -> dict:
    """Static description exposed through ``GET /api/workflow``."""
    return {
        "resource": f"/api/{BLIND_RESOURCE}",
        "sample_resource": f"/api/{BLIND_SAMPLE_RESOURCE}",
        "name": "盲场候选系数封存评审",
        "candidate_alphas": {"min": ALPHA_MIN, "max": ALPHA_MAX, "max_count": MAX_CANDIDATES},
        "default_gain_line": DEFAULT_GAIN_LINE,
        "gain_rule": {**ORIGINAL_GAIN_RULE},
        "rules": [
            "每场预先登记候选岭系数；所有候选共用同一训练片与同一盲样，训练组与盲样组不重合。",
            "全部候选预测封存（内容哈希）后才允许揭盲公开盲样实测。",
            "揭盲后仅允许 interaction_gain >= 原增益线 的候选入选，取盲样 MAE 最低者。",
            "盲样池可被多场共用；一场揭盲后，已封齐的其他场照常评审，未封齐的场须换未揭盲样本并重算。",
            "并发封存与揭盲由确认顺序裁决；封存按候选幂等落账，中断续跑不重复封存。",
            "GET /api/blind-sessions/{id}/decision 按场回读完整评选依据。",
        ],
    }
