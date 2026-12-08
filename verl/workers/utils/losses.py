# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import warnings
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig, LossConfig


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    # breakpoint()
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def geo_token_loss(config: LossConfig, model_output, data: TensorDict, dp_group=None):
    """Geometry-aware token loss with NestedTensor support.

    Behavior:
      - For non-location tokens: standard CE (token-level, teacher forcing)
      - For location tokens: CE + lambda * E_p[|k - y|], where k is loc index (0..N-1)

    Supports both NO_PADDING (NestedTensor) and padded modes.

    Requirements:
      - model_output must contain log_probs and logits
      - data must contain input_ids and loss_mask
      - location token ids should be provided via config.geo_loss_loc_token_ids (list[int])
    """
    # breakpoint()
    log_prob = model_output.get("log_probs", None)
    logits = model_output.get("logits", None)
    
    if log_prob is None or logits is None:
        warnings.warn("log_probs or logits not found in model_output, falling back to sft_loss", stacklevel=1)
        return sft_loss(config, model_output, data, dp_group)

    loc_ids = getattr(config, "geo_loss_loc_token_ids", None)
    if loc_ids is None:
        warnings.warn("geo_loss_loc_token_ids not found in config, falling back to sft_loss", stacklevel=1)
        return sft_loss(config, model_output, data, dp_group)

    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    lambda_geo = float(getattr(config, "geo_loss_coef", 0.1))
    geo_only_for_loc = bool(getattr(config, "geo_loss_only", False))

    # === 质量约束（mass constraint）权重 ===
    # 直觉：鼓励模型在 loc 子词表上分配足够概率质量，避免“逃逸到其他token”来减小几何项
    # 推荐形式：L_mass = -log(sum_{k in loc} p(k) + eps)
    mass_coef = float(getattr(config, "geo_mass_coef", 1.0))
    mass_eps = float(getattr(config, "geo_mass_eps", 1e-8))

    # === 是否使用条件期望（强烈推荐）===
    # 如果不使用条件期望，几何项是 sum_{k in loc} p(k)*|k-y|，模型可以通过减少 sum p_loc 来“整体缩小”几何项
    # 使用条件期望：p(k|loc)=p(k)/sum p_loc，则几何项只刻画 loc 子集内部的形状，逃逸由质量约束单独管
    use_conditional = bool(getattr(config, "geo_use_conditional", True))

    input_ids = data["input_ids"]
    loss_mask = data["loss_mask"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # NestedTensor path: flatten to 1D (same as sft_loss)
        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()
        input_ids_flat = input_ids.values()
        logits_flat = logits.values() if logits.is_nested else logits.view(-1, logits.size(-1))

        # left-shift loss_mask to align with next-token prediction
        shift_mask_flat = torch.roll(loss_mask_flatten, shifts=-1, dims=0)
        
        # shift labels
        shift_labels_flat = torch.roll(input_ids_flat, shifts=-1, dims=0)
        
        # shift logits for geo calculation
        shift_logits_flat = logits_flat

        vocab_size = logits_flat.size(-1)
        device = logits_flat.device

        # CE loss from log_probs (already computed by model)
        # ce_flat: (24632,) CE loss per token, e.g. [2.3, 0.5, 1.2, ...]
        ce_flat = -log_prob_flatten.clone()

        # Prepare location index mapping
        # loc_ids_t: (1001,) location token IDs in vocab
        #   e.g. [150935, 150936, ..., 151935] corresponding to <loc0000>, <loc0001>, ..., <loc1000>
        #   (assuming vocab_size=151936, location tokens at the end of vocab)
        loc_ids_t = torch.tensor(loc_ids, device=device, dtype=torch.long)
        # loc_values: (1001,) geometric values [0.0, 1.0, ..., 1000.0] for each location token
        #   e.g. <loc0000>->0.0, <loc0001>->1.0, <loc0500>->500.0, <loc1000>->1000.0
        loc_values = torch.arange(len(loc_ids), device=device, dtype=torch.float32)

        # id_to_val: (vocab_size,) lookup table mapping token ID -> geometric value
        #   e.g. id_to_val[150935]=0.0, id_to_val[150936]=1.0, id_to_val[1234]=-1.0 (non-location)
        #   where 150935 is <loc0000>, 150936 is <loc0001>, etc. (assuming vocab_size=151936)
        id_to_val = torch.full((vocab_size,), -1.0, device=device)
        id_to_val[loc_ids_t] = loc_values

        # loc_label_mask: (24632,) boolean mask indicating which positions have location token labels
        #   e.g. [False, False, True, False, True, ...] where True = position has <locXXXX> label
        # loc_label_mask = torch.isin(shift_labels_flat, loc_ids_t)
        loc_label_mask = torch.isin(shift_labels_flat, loc_ids_t) & shift_mask_flat.bool()

        # Geo term only for location positions
        # geo_flat: (24632,) geometric loss per token, e.g. [0.0, 0.0, 15.3, 0.0, 2.1, ...]
        geo_flat = torch.zeros_like(ce_flat, dtype=torch.float32)
        if loc_label_mask.any():
            # probs_flat: (24632, 151936) softmax probabilities over entire vocab
            #   e.g. probs_flat[100] = [0.001, 0.002, ..., 0.05, ...] sums to 1.0
            # probs_flat = torch.softmax(shift_logits_flat, dim=-1)

            # === Efficiently compute p(<loc_k>) under the full-vocab softmax (without materializing full softmax) ===
            # 目标：只计算 loc 子集在“全词表 softmax”下的概率 p(k)，避免构造 (T, V) 的 probs_flat（V≈150k 很贵）。
            #
            # 维度符号说明：
            #   - V: vocab_size，全词表大小（例如 ~150000）
            #   - M: loc token 数量（例如 1001，对应 <loc0000>.. <loc1000>）
            #   - T: flatten 后的 token 总数（等价于 logits_flat 的第一维，shift_logits_flat.shape[0]）
            #        在 NO_PADDING(NestedTensor) 路径下，T = batch 内所有样本的 (prompt+response) 长度之和
            #   - N: 本 batch 中“需要应用 geo loss 的 loc 位置数量”
            #        即 loc_label_mask 为 True 的位置个数，N = loc_label_mask.sum()
            #
            # 注意：这里求的是 loc token 在“全词表 softmax”下的概率：
            #   p_loc(k) = exp(z_k) / sum_{v in vocab} exp(z_v),  k ∈ loc
            # 这样才能计算：
            #   S = sum_{k in loc} p_loc(k)  → 质量约束 L_mass = -log(S + eps)
            # 若只在 loc 子集内做 softmax，则 sum_{k in loc} p(k)=1，质量约束会失效。

            logZ = torch.logsumexp(shift_logits_flat, dim=-1)             # (T,)
            # logZ[t] = log( sum_{v=1..V} exp(shift_logits_flat[t, v]) )
            # 全词表 softmax 的 log-normalizer（log partition function），数值稳定。

            logits_loc = shift_logits_flat[:, loc_ids_t]                  # (T, M)
            # 提取 loc 子词表对应的 logits 子矩阵：
            # logits_loc[t, m] = shift_logits_flat[t, loc_ids_t[m]]

            probs_loc_all = torch.exp(logits_loc - logZ.unsqueeze(1))     # (T, M)
            # 计算 loc token 在“全词表 softmax”下的概率（但只算 loc 子集）：
            # probs_loc_all[t, m] = exp(logits_loc[t, m] - logZ[t])
            #                    = exp(z_loc) / sum_{v in vocab} exp(z_v)
            # 等价于先对全词表做 softmax 再取出 loc 子集的那部分概率。

            probs_loc = probs_loc_all[loc_label_mask]                     # (N, M)
            # 仅保留“标签为 loc token 且有效(mask=1)”的位置（loc_label_mask 是 (T,) 的 bool mask）：
            # N = loc_label_mask.sum()，表示本 batch 中有多少个 loc 监督位置。
            # 得到 probs_loc: (N, M)，用于后续：
            #   loc_prob_sum = probs_loc.sum(dim=1)          # (N,)  loc 子集概率质量 S
            #   probs_loc_cond = probs_loc / loc_prob_sum    # (N, M) 条件分布 p(k|loc)（可选）


            # probs_loc: (N, 1001) probabilities over location tokens only, N = number of location tokens
            #   e.g. if N=100, probs_loc[0] = [0.1, 0.7, 0.2, 0.0, ...] means p(<loc0000>)=0.1, p(<loc0001>)=0.7, etc.
            # probs_loc = probs_flat[loc_label_mask][:, loc_ids_t]
            
            # gt_val: (N,) ground truth geometric values for location token positions
            #   e.g. [500.0, 123.0, 999.0, ...] if labels are <loc0500>, <loc0123>, <loc0999>
            gt_val = id_to_val[shift_labels_flat[loc_label_mask]].float()
            
            # Compute E_p[|k - y|]: expected distance under predicted distribution
            # distance_matrix: (N, 1001) |k - y| for each predicted location k and ground truth y
            #   e.g. if gt_val[0]=500, then distance_matrix[0] = [500, 499, 498, ..., 1, 0, 1, ..., 500]
            #        representing |0-500|=500, |1-500|=499, ..., |500-500|=0, ..., |1000-500|=500
            distance_matrix = torch.abs(loc_values.unsqueeze(0) - gt_val.unsqueeze(1))

            loc_prob_sum = probs_loc.sum(dim=1)  # 位置token子集的概率和 (N,)

            # === 质量约束（mass constraint，推荐）===
            # 目标：避免模型把概率“逃逸”到非 loc token 来降低几何项
            # L_mass = -log(sum_{k in loc} p(k) + eps)
            mass_penalty_raw = -torch.log(loc_prob_sum.clamp(min=mass_eps))  # (N_full,)

            # === 条件期望（可选但强烈推荐）===
            # 如果使用条件期望：p(k|loc)=p(k)/sum p_loc
            # 这样几何项只刻画 loc 子集内部形状，逃逸由质量约束单独管
            if use_conditional:
                probs_loc_cond = probs_loc / loc_prob_sum.clamp(min=mass_eps).unsqueeze(1)  # (N_full, 1001)
                geo_val_raw = torch.sum(probs_loc_cond * distance_matrix, dim=1)  # (N_full,)
            else:
                geo_val_raw = torch.sum(probs_loc * distance_matrix, dim=1)  # (N_full,)

            geo_val = lambda_geo * geo_val_raw + mass_coef * mass_penalty_raw  # (N_full,)

            # geo_val: (N,) weighted average of distances: sum_k p(k) * |k - y|
            #   e.g. if probs=[0.1, 0.7, 0.2] and distances=[2, 1, 0], then geo_val = 0.1*2 + 0.7*1 + 0.2*0 = 0.9
            # geo_val = torch.sum(probs_loc * distance_matrix, dim=1)
            
            geo_flat[loc_label_mask] = geo_val

        # Combine CE and geo loss
        if geo_only_for_loc:
            # torch.where(condition, x, y): element-wise selection
            # per_token_flat[i] = (lambda_geo * geo_flat[i]) if loc_label_mask[i] else ce_flat[i]
            per_token_flat = torch.where(loc_label_mask,  geo_flat, ce_flat)
        else:
            per_token_flat = ce_flat + geo_flat

        # Apply mask and aggregate (same as sft_loss)
        loss = masked_sum(per_token_flat, shift_mask_flat) / batch_num_tokens * dp_size

        # === Metrics 专用：仅提取有效位置（loc_mask）的值 ===
        # valid_in_loc: 在 loc_label_mask 为 True 的位置中，哪些是 shift_mask_flat 有效的
        valid_mask = shift_mask_flat.bool()
        total_valid = valid_mask.sum().item()
        loc_mask = loc_label_mask
        non_loc_mask = (~loc_label_mask) & valid_mask
        valid_in_loc = shift_mask_flat[loc_label_mask].bool()  # (N_full,) bool

        # 安全提取有效部分（避免空张量崩溃）
        if loc_label_mask.any() and valid_in_loc.any():
            geo_val_t_valid = geo_val_raw[valid_in_loc]      # (N_valid,)
            loc_prob_sum_valid = loc_prob_sum[valid_in_loc]  # (N_valid,) 有效位置的概率和
            mass_penalty_valid = mass_penalty_raw[valid_in_loc]  # (N_valid,) 质量约束项
            # 验证：geo_flat[loc_mask] ≈ geo_val_t_valid + leak_penalty_valid
        else:
            geo_val_t_valid = torch.tensor([], device=device)
            loc_prob_sum_valid = torch.tensor([], device=device)
            mass_penalty_valid = torch.tensor([], device=device)

        # === Metrics 构建（已对齐当前实现：geo_val 已包含 lambda_geo 和 mass_coef）===
        # 说明：
        #   - geo_val_raw: 纯几何项（条件期望 or 非条件），未乘 lambda_geo
        #   - mass_penalty_raw: 质量约束项 -log(sum p_loc)，未乘 mass_coef
        #   - geo_flat[loc]: geo_val = lambda_geo*geo_val_raw + mass_coef*mass_penalty_raw（真实进入 loss 的项）
        metrics = {
            # ======= 全局均值（在有效 token 上）=======
            "geo_loss/ce_mean": ce_flat[valid_mask].detach().mean().item() if valid_mask.any() else 0.0,
            "geo_loss/geo_mean": geo_flat[valid_mask].detach().mean().item() if valid_mask.any() else 0.0,

            # ======= loc 位置：raw 与 weighted（更利于看量级）=======
            "geo_loss/loc_geo_raw_mean": geo_val_t_valid.detach().mean().item() if valid_in_loc.any() else 0.0,
            "geo_loss/loc_mass_raw_mean": mass_penalty_valid.detach().mean().item() if valid_in_loc.any() else 0.0,
            "geo_loss/loc_geo_weighted_mean": (lambda_geo * geo_val_t_valid).detach().mean().item() if valid_in_loc.any() else 0.0,
            "geo_loss/loc_mass_weighted_mean": (mass_coef * mass_penalty_valid).detach().mean().item() if valid_in_loc.any() else 0.0,

            # ======= 真实贡献（与 loss 同分母）=======
            "geo_loss/ce_contrib": (
                ce_flat[valid_mask].detach().sum().item() / batch_num_tokens * dp_size
                if (valid_mask.any() and batch_num_tokens > 0) else 0.0
            ),
            "geo_loss/geo_contrib": (
                geo_flat[valid_mask].detach().sum().item() / batch_num_tokens * dp_size
                if (valid_mask.any() and batch_num_tokens > 0) else 0.0
            ),

            # ======= 比例（只看 loc 部分的内部组成，不含 CE）=======
            "geo_loss/loc_geo_vs_mass_ratio": (
                (lambda_geo * geo_val_t_valid.detach().sum().item())
                / ((lambda_geo * geo_val_t_valid.detach().sum().item())
                + (mass_coef * mass_penalty_valid.detach().sum().item())
                + 1e-8)
                if valid_in_loc.any() else 0.0
            ),

            # ======= 诊断辅助 =======
            "geo_loss/loc_prob_sum": loc_prob_sum_valid.detach().mean().item() if loc_prob_sum_valid.numel() > 0 else 0.0,
            "geo_loss/loc_ratio": loc_mask.sum().item() / total_valid if total_valid > 0 else 0.0,
        }


    else:
        raise NotImplementedError("Padded tensor mode is not yet implemented in geo_token_loss.")
        # NOTE: 
        # TODO: Check and implement for padded tensor case

    return loss, metrics


def geo_token_loss_soft_label(config: LossConfig, model_output, data: TensorDict, dp_group=None):
    """Soft label-based token loss with NestedTensor support.

    Behavior:
      - For non-location tokens: standard CE (token-level, teacher forcing)
      - For location tokens: CE with soft labels q(k) proportional to exp(-|k - y|/tau), where k is loc index (0..N-1)

    Supports both NO_PADDING (NestedTensor) and padded modes.
    """
    log_prob = model_output.get("log_probs", None)
    logits = model_output.get("logits", None)
    
    if log_prob is None or logits is None:
        warnings.warn("log_probs or logits not found in model_output, falling back to sft_loss", stacklevel=1)
        return sft_loss(config, model_output, data, dp_group)

    loc_ids = getattr(config, "geo_loss_loc_token_ids", None)
    if loc_ids is None:
        warnings.warn("geo_loss_loc_token_ids not found in config, falling back to sft_loss", stacklevel=1)
        return sft_loss(config, model_output, data, dp_group)

    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    lambda_geo = float(getattr(config, "geo_loss_coef", 0.1))
    geo_only_for_loc = bool(getattr(config, "geo_loss_only", False))

    # === 质量约束（mass constraint）权重 ===
    mass_coef = float(getattr(config, "geo_mass_coef", 1.0))
    mass_eps = float(getattr(config, "geo_mass_eps", 1e-8))

    # === 是否使用条件期望（强烈推荐）===
    use_conditional = bool(getattr(config, "geo_use_conditional", True))

    input_ids = data["input_ids"]
    loss_mask = data["loss_mask"]

    # === 温度系数（tau）定义 ===
    tau = float(getattr(config, "geo_loss_tau", 1.0))  # 控制距离对概率分布的影响

    if pad_mode == DatasetPadMode.NO_PADDING:
        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()
        input_ids_flat = input_ids.values()
        logits_flat = logits.values() if logits.is_nested else logits.view(-1, logits.size(-1))

        # left-shift loss_mask to align with next-token prediction
        shift_mask_flat = torch.roll(loss_mask_flatten, shifts=-1, dims=0)
        
        # shift labels
        shift_labels_flat = torch.roll(input_ids_flat, shifts=-1, dims=0)
        
        # shift logits for geo calculation
        shift_logits_flat = logits_flat

        vocab_size = logits_flat.size(-1)
        device = logits_flat.device

        # CE loss from log_probs (already computed by model)
        ce_flat = -log_prob_flatten.clone()

        # Prepare location index mapping
        loc_ids_t = torch.tensor(loc_ids, device=device, dtype=torch.long)
        loc_values = torch.arange(len(loc_ids), device=device, dtype=torch.float32)

        id_to_val = torch.full((vocab_size,), -1.0, device=device)
        id_to_val[loc_ids_t] = loc_values

        loc_label_mask = torch.isin(shift_labels_flat, loc_ids_t) & shift_mask_flat.bool()

        # Geo term only for location positions
        geo_flat = torch.zeros_like(ce_flat, dtype=torch.float32)
        if loc_label_mask.any():
            # Calculate q(k) for soft label CE loss
            gt_val = id_to_val[shift_labels_flat[loc_label_mask]].float()
            
            # Compute q(k) using distance-based softmax
            distance_matrix = torch.abs(loc_values.unsqueeze(0) - gt_val.unsqueeze(1))  # (N, M)
            q_loc = torch.exp(-distance_matrix / tau)  # Soft labels based on distance, (N, M)
            q_loc = q_loc / q_loc.sum(dim=1, keepdim=True)  # Normalize to get probabilities

            # Compute soft-label CE loss for loc tokens (only at loc positions)
            probs_loc = F.softmax(shift_logits_flat, dim=-1)[loc_label_mask][:, loc_ids_t]
            loss = -torch.sum(q_loc * torch.log(probs_loc.clamp_min(1e-12)), dim=1)  # Soft-label CE loss

            geo_flat[loc_label_mask] = loss

        # Combine CE and geo loss
        if geo_only_for_loc:
            per_token_flat = torch.where(loc_label_mask, geo_flat, ce_flat)
        else:
            per_token_flat = ce_flat + geo_flat

        # Apply mask and aggregate (same as sft_loss)
        loss = masked_sum(per_token_flat, shift_mask_flat) / batch_num_tokens * dp_size

        # === Metrics ===
        metrics = {
            "geo_loss/ce_mean": ce_flat[shift_mask_flat.bool()].detach().mean().item() if shift_mask_flat.any() else 0.0,
            "geo_loss/geo_mean": geo_flat[shift_mask_flat.bool()].detach().mean().item() if shift_mask_flat.any() else 0.0,
            # More metrics for tracking geo loss contributions and ratios
        }

    else:
        raise NotImplementedError("Padded tensor mode is not yet implemented in geo_token_loss.")
    
    return loss, metrics


def _slice_response_from_unpad_output(tensor: torch.Tensor, data: TensorDict) -> torch.Tensor:
    """Slice response from unpad model output.

    Args:
        tensor: model output tensor of shape [bsz, 1]
        data: TensorDict with "prompt_ids", "response_ids", "attention_mask"

    Returns:
        tensor: sliced response tensor of shape [bsz, max_response_len]
    """
    values = tensor.values() if tensor.is_nested else tensor
    prompt_ids = data["prompts"]
    response_ids = data["responses"]
    attention_mask = data["attention_mask"]

    if prompt_ids.is_nested:
        prompt_lens = prompt_ids.offsets().diff()
        response_lens = response_ids.offsets().diff()
        max_response_len = response_ids.offsets().max().item()
    else:
        assert not attention_mask.is_nested
        prompt_lens = attention_mask[:, : prompt_ids.shape[1]].sum(dim=1)
        response_lens = attention_mask[:, prompt_ids.shape[1] :].sum(dim=1)
        max_response_len = response_ids.shape[1]

    sequence_lens = prompt_lens + response_lens
    sequence_offsets = sequence_lens.cumsum(dim=0)
    assert sequence_offsets[-1].item() == values.shape[0]

    response_list = []
    for resp_len, seq_offset in zip(response_lens, sequence_offsets, strict=True):
        pad_size = max_response_len - resp_len
        # left-shift model output by one token for log_probs/values
        response_list.append(F.pad(values[seq_offset - resp_len - 1 : seq_offset - 1], (0, pad_size)))

    output = torch.stack(response_list, dim=0)
    return output


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    log_prob = _slice_response_from_unpad_output(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = _slice_response_from_unpad_output(entropy, data)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
    )

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = _slice_response_from_unpad_output(model_output["values"], data)  # (bsz, response_length)

    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
    )

    metrics = {}

    metrics.update(
        {
            "critic/vf_loss": vf_loss.detach().item(),
            "critic/vf_clipfrac": vf_clipfrac.detach().item(),
            "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
        }
    )

    return vf_loss, metrics
