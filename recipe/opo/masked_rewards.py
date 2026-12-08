"""Explicit missing-component advantages; missing values never enter baselines."""
from collections import defaultdict


def masked_group_advantages(values, valid, group_ids, *, normalize=True, epsilon=1e-6):
    import torch
    groups = defaultdict(list)
    for i, group in enumerate(group_ids):
        groups[group].append(i)
    result = values.new_zeros(values.shape[0])
    for ids in groups.values():
        v, mask = values[ids], valid[ids].bool()
        if mask.all():
            scores = v.sum(-1)
            mean = scores.mean() if len(ids) > 1 else scores.new_tensor(0.)
            std = scores.std() if len(ids) > 1 else scores.new_tensor(1.)
            result[ids] = (scores - mean) / (std + epsilon) if normalize else scores - mean
            continue
        centered = torch.zeros_like(v)
        for component in range(v.shape[1]):
            observed = mask[:, component]
            if observed.sum() >= 2:
                centered[observed, component] = v[observed, component] - v[observed, component].mean()
        total = centered.sum(-1)
        # Estimate a common scale only from fully observed outcomes. If fewer
        # than two or no variance, retain weighted centered rewards unscaled.
        complete = mask.all(-1)
        scale = total[complete].std() if complete.sum() >= 2 else total.new_tensor(1.)
        if not torch.isfinite(scale) or scale <= epsilon:
            scale = total.new_tensor(1.)
        result[ids] = total / (scale + epsilon) if normalize else total
    return result


def check_judge_health(extra, *, max_rate=.05, min_calls=32):
    final = list(extra.get("global_reward_valid", []))
    evidence_calls = sum(extra.get("judge_evidence_attempted", []))
    evidence_failed = sum(extra.get("judge_evidence_failed", []))
    calls = len(final) - sum(extra.get("invalid_tool_turn", [])) + evidence_calls
    failed = sum(not x for x in final) + evidence_failed
    rate = failed / calls if calls else 0.
    if calls >= min_calls and rate > max_rate:
        raise RuntimeError(f"Judge circuit breaker: {failed}/{calls} failed calls, above {max_rate:.1%}")
    return {"judge/failed_calls": failed, "judge/total_calls": calls, "judge/failure_rate": rate}
