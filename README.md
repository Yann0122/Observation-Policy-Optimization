# OPO: Observation Policy Optimization

Official implementation of **Learning Where to Look: Observation Policy Optimization for Thinking with Images** (NeurIPS 2026).

[📄 Paper](https://arxiv.org/abs/2611.04943) · [🤗 OPO-8B Model](https://huggingface.co/Yann0122/OPO-8B) · [🤗 Training Data](https://huggingface.co/datasets/ChenShawn/DeepEyes-Datasets-47k)

## Overview

[![Overview of OPO: uncertainty-guided observation branching and evidence-localized advantage attribution.](assets/architecture.png)](assets/architecture.png)

OPO learns where to look when reasoning with images through two components:

- **Uncertainty-guided Observation Branching (UOB):** explores alternative observation actions from shared reasoning prefixes.
- **Evidence-Localized Advantage Attribution (ELAA):** assigns visual evidence feedback to the corresponding observation actions.

## Installation

Use a Linux x86-64 machine with Python 3.10, eight 80 GB NVIDIA GPUs, a CUDA toolkit with `nvcc`, and a driver that supports CUDA 12.8. Package versions are recorded in [environment.json](docs/environment.json). Run the commands from the repository root.

```bash
conda create -n opo python=3.10 -y
conda activate opo
bash scripts/setup_env.sh
```

During training, OPO uses `qwen3.7-flash` by default through DashScope to judge answer correctness and whether an image crop provides the evidence needed to answer the question. During evaluation, exact option matches are scored locally, and `qwen3.8-flash` is the default judge for other valid answers. Before starting training or evaluation, activate the environment and set your API key in the same terminal.

```bash
conda activate opo
export DASHSCOPE_API_KEY="your-dashscope-api-key"
```

## Model and data

For training, download the Qwen3-VL-8B-Instruct base model and the three DeepEyes training files (47,052 examples). For evaluation of the published weights, skip to the benchmark downloads below.

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir models/Qwen3-VL-8B-Instruct

hf download --repo-type dataset ChenShawn/DeepEyes-Datasets-47k \
  --revision 5546681e28fa2eda9f60a9ea9dd0cf291216ded3 --include '*.parquet' \
  --local-dir data/DeepEyes-Datasets-47k
```

Both training and standalone evaluation use the following benchmark data.

```bash
hf download --repo-type dataset craigwu/vstar_bench \
  --revision d9ae62c903da0c98336e85c5ee89cd863b04b4da \
  --include 'direct_attributes/*' 'relative_position/*' --local-dir data/benchmarks/vstar_bench

hf download --repo-type dataset DreamMr/HR-Bench hr_bench_4k.tsv hr_bench_8k.tsv \
  --revision 83b9013d6293b85dc507e87199ca52517536939c --local-dir data/benchmarks/hrbench
```

## Training

With the `opo` environment active and the judge key exported, launch training from the repository root:

```bash
bash scripts/train_opo_8b.sh
```

Checkpoints and evaluations are saved under `outputs/OPO-8B`. To use other directories, pass `--model-path`, `--data-dir`, `--bench-dir` or `--output-dir`.

The recipe trains for 200 steps at a learning rate of `1e-6`, with 64 questions per step and eight rollouts per question. It uses the fast image processor on CPU, branching thresholds of `0.10` and `0.50`, and a sibling IoU threshold of `0.99`. Both training judges use `qwen3.7-flash`. To resume interrupted training, rerun the same command.

## Evaluation

To evaluate the published OPO-8B model, download the weights once:

```bash
hf download Yann0122/OPO-8B --local-dir models/OPO-8B
```

With the benchmark data and judge key ready, run all three benchmarks from the repository root:

```bash
python -m scripts.eval_checkpoint \
  --model-path models/OPO-8B \
  --bench-dir data/benchmarks \
  --output-dir outputs/eval-OPO-8B \
  --gpus 8
```

The command uses eight GPUs by default. It prints the V*, HR-Bench 4K and HR-Bench 8K accuracies as fractions and saves them under `scores` in `outputs/eval-OPO-8B/summary.json`.

Training evaluates every 20 steps. To score your own checkpoint with the same protocol, specify its model and output directories. For example:

```bash
python -m scripts.eval_checkpoint \
  --model-path outputs/OPO-8B/checkpoints/global_step_160/actor/huggingface \
  --bench-dir data/benchmarks \
  --output-dir outputs/eval-step-160 \
  --gpus 8
```

The evaluator runs V*, HR-Bench 4K and HR-Bench 8K. Generation uses up to ten turns and 1,024 new tokens per turn. Exact multiple-choice answers are scored locally and other valid answers are judged by `qwen3.8-flash`. The output directory contains the predictions, per-example scores and `summary.json`. Each checkpoint should have its own output directory.

## Citation

```bibtex
@misc{wang2026opo,
  title={Learning Where to Look: Observation Policy Optimization for Thinking with Images},
  author={Wang, Junfeng and Liu, Jiawei and Xu, Yongchao and Jiang, Tao and Ai, Jiangbo and Zhang, Jin and Wang, Chong and Zhang, Qixing},
  year={2026},
  eprint={2611.04943},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.04943}
}
```

## Acknowledgments

Our work builds on [verl](https://github.com/volcengine/verl), [DeepEyes](https://github.com/Visual-Agent/DeepEyes), and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). See [LICENSE](LICENSE) and [Notice.txt](Notice.txt) for license and attribution details.
