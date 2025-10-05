# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for working with YAML files."""

import os
import glob
import yaml


def safe_load_yaml(yaml_file_path):
    """
    Load yaml dictionary from file.
    """
    if not yaml_file_path.endswith('.yaml'):
        raise ValueError(f"Invalid yaml file path: {yaml_file_path}")

    with open(yaml_file_path, 'r') as yaml_file:
        return yaml.safe_load(yaml_file)

def safe_load_yaml_from_dir(yaml_dir_path):
    """
    Load yaml dictionary from directory.
    """
    yaml_dict = dict()
    if not os.path.isdir(yaml_dir_path):
        raise ValueError(f"Invalid yaml directory path: {yaml_dir_path}")

    for yaml_file_path in glob.glob(os.path.join(yaml_dir_path, '*.yaml')):
        with open(yaml_file_path, 'r') as f:
            yaml_data = yaml.safe_load(f)
        for name, data in yaml_data.items():
            if name in yaml_dict:
                raise ValueError(f"Duplicate yaml object with name '{name}'.")
            yaml_dict[name] = data

    return yaml_dict
