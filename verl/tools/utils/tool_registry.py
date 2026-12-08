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

from importlib import import_module

from omegaconf import OmegaConf

from verl.tools.schemas import OpenAIFunctionToolSchema


def initialize_tools_from_config(tools_config_file):
    """Instantiate the native tools and their model-visible schemas from YAML."""
    tool_list = []
    for entry in OmegaConf.load(tools_config_file).tools:
        if entry.config.type != "native":
            raise ValueError(f"Expected a native tool, got {entry.config.type!r}")
        module, name = entry.class_name.rsplit(".", 1)
        tool_class = getattr(import_module(module), name)
        schema = OpenAIFunctionToolSchema.model_validate(OmegaConf.to_container(entry.tool_schema, resolve=True))
        config = OmegaConf.to_container(entry.config, resolve=True)
        tool_list.append(tool_class(config=config, tool_schema=schema))
    return tool_list
