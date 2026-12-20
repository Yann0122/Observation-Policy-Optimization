# OPO: Observation Policy Optimization

Official implementation of **Learning Where to Look: Observation Policy Optimization for Thinking with Images** (NeurIPS 2026).

[📄 Paper](https://arxiv.org/abs/2611.04943) · [🤗 OPO-8B Model](https://huggingface.co/Yann0122/OPO-8B) · [🤗 Training Data](https://huggingface.co/datasets/ChenShawn/DeepEyes-Datasets-47k)

## Overview

[![Overview of OPO: uncertainty-guided observation branching and evidence-localized advantage attribution.](assets/architecture.png)](assets/architecture.png)

OPO learns where to look when reasoning with images through two components:

- **Uncertainty-guided Observation Branching (UOB):** explores alternative observation actions from shared reasoning prefixes.
- **Evidence-Localized Advantage Attribution (ELAA):** assigns visual evidence feedback to the corresponding observation actions.

## Results

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th>
      <th rowspan="2">Tool</th>
      <th rowspan="2">Param.</th>
      <th colspan="3">V*</th>
      <th colspan="3">HR-Bench 4K</th>
      <th colspan="3">HR-Bench 8K</th>
    </tr>
    <tr>
      <th>Attr.</th><th>Spatial</th><th>Overall</th>
      <th>FSP</th><th>FCP</th><th>Overall</th>
      <th>FSP</th><th>FCP</th><th>Overall</th>
    </tr>
  </thead>
  <tbody>
    <tr><th colspan="12" align="left">Closed-source models</th></tr>
    <tr align="center">
      <td align="left">GPT-5 mini</td><td>–</td><td>–</td>
      <td>–</td><td>–</td><td>78.6</td> <td>–</td><td>–</td><td>78.6</td> <td>–</td><td>–</td><td>74.4</td>
    </tr>
    <tr align="center">
      <td align="left">GPT-5.2</td><td>–</td><td>–</td>
      <td>–</td><td>–</td><td>75.9</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">Claude Opus 4.6</td><td>–</td><td>–</td>
      <td>–</td><td>–</td><td>66.5</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">Gemini-3 Pro</td><td>–</td><td>–</td>
      <td>–</td><td>–</td><td>88.0</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">Kimi K2.5</td><td>–</td><td>1T-A32B</td>
      <td>–</td><td>–</td><td>77.0</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr><th colspan="12" align="left">Open-source models</th></tr>
    <tr align="center">
      <td align="left">LLaVA-OV</td><td>×</td><td>7B</td>
      <td>75.7</td><td>75.0</td><td>75.4</td> <td>72.0</td><td>54.0</td><td>63.0</td> <td>67.3</td><td>52.3</td><td>59.8</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen2.5-VL</td><td>×</td><td>7B</td>
      <td>73.9</td><td>67.1</td><td>71.2</td> <td>85.2</td><td>52.2</td><td>68.8</td> <td>78.8</td><td>51.8</td><td>65.3</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen2.5-VL</td><td>×</td><td>32B</td>
      <td>87.8</td><td>88.1</td><td>87.9</td> <td>89.8</td><td>58.0</td><td>73.9</td> <td>84.5</td><td>56.3</td><td>70.4</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3-VL</td><td>Zoom</td><td>235B-A22B</td>
      <td>–</td><td>–</td><td>93.7</td> <td>–</td><td>–</td><td><ins>85.4</ins></td> <td>–</td><td>–</td><td><strong>82.4</strong></td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3-VL</td><td>Zoom</td><td>30B-A3B</td>
      <td>–</td><td>–</td><td>89.5</td> <td>–</td><td>–</td><td>82.5</td> <td>–</td><td>–</td><td>79.3</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3-VL</td><td>Zoom</td><td>32B</td>
      <td>–</td><td>–</td><td>91.1</td> <td>–</td><td>–</td><td>84.6</td> <td>–</td><td>–</td><td>81.6</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3.5</td><td>–</td><td>397B-A17B</td>
      <td>–</td><td>–</td><td>91.1</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3.5</td><td>Code</td><td>397B-A17B</td>
      <td>–</td><td>–</td><td><strong>95.8</strong></td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">Qwen3-VL-8B†</td><td>Zoom</td><td>8B</td>
      <td>91.3</td><td>82.9</td><td>88.0</td> <td><ins>92.5</ins></td><td><ins>70.3</ins></td><td>81.4</td> <td>87.8</td><td><ins>65.3</ins></td><td>76.5</td>
    </tr>
    <tr><th colspan="12" align="left">Specialized visual reasoning methods</th></tr>
    <tr align="center">
      <td align="left">SEAL</td><td>WF</td><td>7B</td>
      <td>74.8</td><td>76.3</td><td>75.4</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">DyFo</td><td>WF</td><td>7B</td>
      <td>80.0</td><td>82.9</td><td>81.2</td> <td>–</td><td>–</td><td>–</td> <td>–</td><td>–</td><td>–</td>
    </tr>
    <tr align="center">
      <td align="left">ZoomEye</td><td>WF</td><td>7B</td>
      <td><ins>93.9</ins></td><td>85.5</td><td>90.6</td> <td>84.3</td><td>55.0</td><td>69.6</td> <td><ins>88.5</ins></td><td>50.0</td><td>69.3</td>
    </tr>
    <tr align="center">
      <td align="left">DeepEyes</td><td>Zoom</td><td>7B</td>
      <td>91.3</td><td><ins>88.2</ins></td><td>90.1</td> <td>91.3</td><td>59.0</td><td>75.1</td> <td>86.8</td><td>58.5</td><td>72.6</td>
    </tr>
    <tr align="center">
      <td align="left">DeepEyesV2</td><td>General</td><td>7B</td>
      <td>–</td><td>–</td><td>81.8</td> <td>–</td><td>–</td><td>77.9</td> <td>–</td><td>–</td><td>73.8</td>
    </tr>
    <tr align="center">
      <td align="left">Thyme-RL</td><td>Code</td><td>7B</td>
      <td>83.5</td><td>80.3</td><td>82.2</td> <td>91.0</td><td>63.0</td><td>77.0</td> <td>86.5</td><td>57.5</td><td>72.0</td>
    </tr>
    <tr align="center">
      <td align="left">ZwZ-8B</td><td>×</td><td>8B</td>
      <td>–</td><td>–</td><td>91.1</td> <td>–</td><td>–</td><td>84.4</td> <td>–</td><td>–</td><td><ins>82.0</ins></td>
    </tr>
    <tr align="center">
      <td align="left">SenseNova-MARS</td><td>C+S</td><td>8B</td>
      <td>–</td><td>–</td><td>92.2</td> <td>–</td><td>–</td><td>83.1</td> <td>–</td><td>–</td><td>78.4</td>
    </tr>
    <tr><th colspan="12" align="left">Ours</th></tr>
    <tr align="center">
      <td align="left"><a href="https://huggingface.co/Yann0122/OPO-8B">OPO-8B</a></td><td>Zoom</td><td>8B</td>
      <td><strong>95.65</strong></td><td><strong>93.42</strong></td><td><ins>94.76</ins></td> <td><strong>96.25</strong></td><td><strong>76.00</strong></td><td><strong>86.13</strong></td> <td><strong>90.50</strong></td><td><strong>70.75</strong></td><td>80.63</td>
    </tr>
  </tbody>
</table>

**Bold** and <ins>underline</ins> indicate the highest and second-highest reported accuracies in each column, respectively. A dash (–) indicates an unreported or inapplicable result. LLaVA-OV stands for LLaVA-OneVision.

**Tool** · Zoom = image zoom-in · WF = visual search workflow · Code = code execution · General = general-purpose tools · C+S = cropping and search · × = no tool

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
