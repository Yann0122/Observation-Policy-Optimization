# Judge service

The training recipe uses `qwen3.7-flash` for both the answer reward and the crop evidence reward. Benchmark evaluation uses `qwen3.8-flash`. Configure an HTTPS Chat Completions endpoint that serves both model IDs and accepts image data URLs.

Set your DashScope API key in the terminal where you run training or evaluation.

```bash
export DASHSCOPE_API_KEY="your-dashscope-api-key"
```

The default endpoint is `https://dashscope.aliyuncs.com/compatible-mode/v1`. Export `OPO_JUDGE_BASE_URL` to use another compatible endpoint.

The answer judge receives the question, reference and predicted answer. The evidence judge receives the question, reference and resized crop as a PNG. Requests use temperature zero and disable thinking. Training masks unavailable reward components. Benchmark scoring retries unavailable verdicts and requires a score for every question before writing the summary.

Training uses the [answer rubric](../recipe/opo/rewards.py) and the [crop evidence rubric](../recipe/opo/judge_prompts.py). See [evaluation](../evaluation/) for the benchmark scoring prompt and option-matching rule.
