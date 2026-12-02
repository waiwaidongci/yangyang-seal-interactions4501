"""Protocol rules that must hold without any database or HTTP stack."""
import pytest

from src.domain import blind as b
from src.domain.fixture import sample_rows


ROWS = sample_rows()
IDS = [row["id"] for row in ROWS]


def test_validate_plan_accepts_shared_disjoint_groups():
    plan = b.validate_plan(ROWS, IDS[:120], IDS[120:150], [0.1, 0.5, 1.0], 0.05)
    assert plan["training_ids"] == IDS[:120]
    assert plan["blind_ids"] == IDS[120:150]
    assert plan["candidate_alphas"] == [0.1, 0.5, 1.0]


@pytest.mark.parametrize(
    "training,blind,alphas,line",
    [
        (IDS[:120], IDS[115:125], [0.5], 0.05),            # overlap (115..119)
        (IDS[:120], ["nope-1", "nope-2"], [0.5], 0.05),     # unknown ids
        (IDS[:3], IDS[3:10], [0.5], 0.05),                  # too few training
        (IDS[:120], IDS[120:150], [0.5, 0.5], 0.05),        # duplicate alpha
        (IDS[:120], IDS[120:150], [0.001], 0.05),           # alpha below range
        (IDS[:120], IDS[120:150], [21.0], 0.05),           # alpha above range
        (IDS[:120], IDS[120:150], [0.5], 1.5),              # line out of range
        ([], IDS[120:150], [0.5], 0.05),                    # empty training
    ],
)
def test_validate_plan_rejects_invalid_plans(training, blind, alphas, line):
    with pytest.raises(b.BlindPlanError):
        b.validate_plan(ROWS, training, blind, alphas, line)


def test_seal_digest_is_deterministic_and_sensitive():
    predictions = {identifier: 1.23 for identifier in IDS[120:150]}
    kwargs = dict(session_id="s1", panel_revision=1, candidate_index=0, alpha=0.5,
                  dataset_checksum="c" * 64, training_ids=IDS[:120], blind_ids=IDS[120:150],
                  predictions=predictions)
    first = b.seal_digest(**kwargs)
    second = b.seal_digest(**kwargs)
    assert first == second and len(first) == 64
    changed = dict(kwargs, predictions={k: v + 1 for k, v in predictions.items()})
    assert b.seal_digest(**changed) != first
    changed_alpha = dict(kwargs, alpha=0.6)
    assert b.seal_digest(**changed_alpha) != first


def test_predictions_do_not_use_blind_targets_and_are_finite():
    predictions = b.predict_blind({row["id"]: row for row in ROWS}, IDS[:120], IDS[120:150], 0.5)
    assert set(predictions) == set(IDS[120:150])
    assert all(isinstance(value, float) and value == value for value in predictions.values())


def test_evaluate_and_select_applies_original_gain_line():
    rows_by_id = {row["id"]: row for row in ROWS}
    seals = []
    for index, alpha in enumerate([0.1, 0.5, 1.0]):
        predictions = b.predict_blind(rows_by_id, IDS[:120], IDS[120:150], alpha)
        seals.append({"candidate_index": index, "ridge_alpha": alpha, "predictions": predictions})

    evaluation = b.evaluate_session(
        rows=ROWS, dataset_checksum="x" * 64, training_ids=IDS[:120],
        blind_ids=IDS[120:150], seals=seals, gain_line=0.05,
    )
    candidates = evaluation["candidates"]
    assert len(candidates) == 3
    for candidate in candidates:
        assert candidate["interaction_gain"] >= 0.8  # strong synthetic interaction
        assert candidate["eligible"] is True
        assert len(candidate["records"]) == 30
        assert set(candidate["records"][0]) == {"id", "actual_peel_n", "estimated_peel_n", "abs_error_n"}

    selection = evaluation["selection"]
    assert selection["outcome"] == "selected"
    eligible = [c for c in candidates if c["eligible"]]
    expected_winner = min(eligible, key=lambda c: (c["blind_mae_n"], c["ridge_alpha"], c["candidate_index"]))
    assert selection["selected"]["candidate_key"] == expected_winner["candidate_key"]
    assert selection["ranking"] == [c["candidate_key"] for c in sorted(
        eligible, key=lambda c: (c["blind_mae_n"], c["ridge_alpha"], c["candidate_index"]))]


def test_high_gain_line_leaves_no_winner():
    rows_by_id = {row["id"]: row for row in ROWS}
    predictions = b.predict_blind(rows_by_id, IDS[:120], IDS[120:150], 0.5)
    evaluation = b.evaluate_session(
        rows=ROWS, dataset_checksum="x" * 64, training_ids=IDS[:120],
        blind_ids=IDS[120:150],
        seals=[{"candidate_index": 0, "ridge_alpha": 0.5, "predictions": predictions}],
        gain_line=0.999,
    )
    assert evaluation["candidates"][0]["eligible"] is False
    assert evaluation["selection"]["selected"] is None
    assert evaluation["selection"]["outcome"] == "no_candidate_passes_gain_line"


def test_swap_revealed_panel_is_deterministic_and_disjoint():
    current = IDS[120:150]  # 30 blind coupons
    revealed = set(IDS[120:140])  # first 20 opened
    new_ids, swapped = b.swap_revealed_panel(
        rows=ROWS, training_ids=IDS[:120], current_blind_ids=current,
        revealed_observation_ids=revealed,
    )
    assert len(new_ids) == len(current) == 30
    assert len(swapped) == 20
    assert [item["observation_id"] for item in swapped] == IDS[120:140]
    assert [item["replacement_id"] for item in swapped] == IDS[150:170]
    assert set(new_ids).isdisjoint(IDS[:120])
    assert set(new_ids).isdisjoint(revealed)
    assert len(set(new_ids)) == len(new_ids)
    # Unrevealed members of the old panel stay in place.
    assert new_ids[20:] == IDS[140:150]
    # Deterministic across calls.
    again, again_swapped = b.swap_revealed_panel(
        rows=ROWS, training_ids=IDS[:120], current_blind_ids=current,
        revealed_observation_ids=revealed,
    )
    assert again == new_ids and again_swapped == swapped


def test_swap_raises_when_no_fresh_coupons_remain():
    small = ROWS[:20]
    small_ids = [row["id"] for row in small]
    with pytest.raises(b.BlindPlanError):
        b.swap_revealed_panel(
            rows=small, training_ids=small_ids[:6], current_blind_ids=small_ids[6:],
            revealed_observation_ids=set(small_ids[6:]),
        )


def test_protocol_summary_documents_original_line():
    summary = b.protocol_summary()
    assert summary["default_gain_line"] == pytest.approx(0.05)
    assert summary["gain_rule"]["threshold"] == 0.05
    assert summary["resource"] == "/api/blind-sessions"
