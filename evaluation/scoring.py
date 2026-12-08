"""Benchmark option matching, semantic judging and resumable scoring."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
from urllib.parse import urlsplit

from recipe.opo.judge_client import DEFAULT_MODEL, FatalJudgeError, request_verdict


def exact_option_match(prediction, reference):
    """Return 0/1 for unambiguous option labels, otherwise defer to the judge."""
    pred = re.fullmatch(r"\s*([A-F])\.?\s*", str(prediction))
    ref = re.fullmatch(r"\s*([A-F])\.?\s*", str(reference))
    if pred is None or ref is None:
        return None
    return int(pred.group(1) == ref.group(1))


SCORE_PROMPT = ("You are an expert evaluator. Decide whether the model answer is semantically "
                "equivalent to the standard answer given the question. Be strict. "
                "Output exactly CORRECT or INCORRECT, without explanation.\n"
                "Question: {question}\nStandard answer: {answer}\n"
                "Model answer: {prediction}")


def score_row(row):
    if str(row.get("error", "")).startswith("inference_error:"):
        raise RuntimeError("Benchmark inference runtime error")
    if row.get("status") != "success":
        return 0
    pred = row["pred_ans"]
    reference_option = row["answer"] if "category" in row else "A"
    rule = exact_option_match(pred, reference_option)
    if rule is not None:
        return rule
    prompt = SCORE_PROMPT.format(question=row['question'],
                                answer=row.get('answer_str', row['answer']), prediction=pred)
    verdict = request_verdict(prompt)
    if verdict not in {"CORRECT", "INCORRECT"}:
        raise RuntimeError("Benchmark judge returned invalid label")
    return int(verdict == "CORRECT")


def score_protocol():
    """Only public scoring configuration; never include authentication values."""
    endpoint = os.environ.get("OPO_JUDGE_BASE_URL", "").strip().rstrip("/")
    parsed = urlsplit(endpoint)
    if endpoint and (parsed.scheme != "https" or not parsed.netloc or parsed.username
                     or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Judge endpoint must be HTTPS without embedded credentials or query")
    return {"version": 1, "rule": "exact-uppercase-A-F-or-semantic-judge",
            "protocol_errors": "zero", "runtime_errors": "unscored",
            "vstar_reference": "A", "hrbench_reference": "answer",
            "prompt": SCORE_PROMPT, "labels": ["CORRECT", "INCORRECT"],
            "judge_model": os.environ.get("OPO_REWARD_MODEL", DEFAULT_MODEL),
            "judge_endpoint": endpoint,
            "judge_api": "chat-completions", "enable_thinking": False,
            "temperature": 0, "max_tokens": 128,
            "judge_format_protocol": "strict-label-format-retry-v1"}


def score_rows(rows, recovery, *, attempts=3):
    """Retry missing verdicts only; a failed judge never becomes an accuracy."""
    if attempts < 1:
        raise ValueError("Scoring attempts must be positive")
    scores = [None] * len(rows)
    pending = list(range(len(rows)))
    for attempt in range(attempts):
        failed = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(recovery.score, index, rows[index], score_row): index
                       for index in pending}
            try:
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        scores[index] = future.result()
                    except FatalJudgeError:
                        raise
                    except (RuntimeError, ValueError) as exc:
                        failed[index] = exc
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        if not failed:
            return scores
        if attempt + 1 == attempts:
            raise failed[min(failed)]
        pending = sorted(failed)
        print(f"BENCHMARK_SCORE_RETRY attempt={attempt + 2}/{attempts} pending={len(pending)}", flush=True)
    raise AssertionError("Unreachable scoring state")
