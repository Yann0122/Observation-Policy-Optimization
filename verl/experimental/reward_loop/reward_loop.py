# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import ray
from omegaconf import DictConfig

from verl.protocol import DataProto
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local

from .reward_manager import get_reward_manager_cls


@ray.remote
class RewardLoopWorker:
    """Score completed rollouts with the configured answer and crop judges."""

    def __init__(self, config: DictConfig):
        from verl.trainer.ppo.reward import get_custom_reward_fn

        tokenizer_path = copy_to_local(config.actor_rollout_ref.model.path)
        tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=True)
        reward_manager_cls = get_reward_manager_cls(config.reward_manager.name)
        self.reward_loop = reward_manager_cls(config, tokenizer, get_custom_reward_fn(config))

    async def compute_score(self, data: DataProto) -> dict:
        assert len(data) == 1, "RewardLoopWorker expects one trajectory"
        return await self.reward_loop.run_single(data)
