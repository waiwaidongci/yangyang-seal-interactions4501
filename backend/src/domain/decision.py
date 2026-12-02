"""Handoff criterion for 纸盒封签压合组合."""


RULE = {"metric": 'interaction_gain', "operator": '>=', "threshold": 0.05,
        "success_action": 'schedule_joint_trial', "fallback_action": 'repeat_seal_coupon_test'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
