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

import os
from typing import Dict, Any, List

from code_generator import CodeGenerator
import constants as C
from utils import format_directory


class OpsBaseGenerator(CodeGenerator):
    """Generator for ops base class definitions."""
    def __init__(self):
        """
        Initialize the generator.
        """
        super().__init__([C.OPS_BASE_TEMPLATES_DIR], C.OPS_INFER_AUTO_GEN_DIR)

    def generate(self, ops_defs: List[List[dict[str, Any]]]) -> None:
        """Generate code for ops base class definitions"""
        for ops_def in ops_defs:
            for op_def in ops_def:
                self._generate_header(op_def)
                self._generate_source(op_def)
        print(f"Generate ops base definitions in {self.output_dir} success")

        # Apply clang-format to the generated code if available
        format_directory(self.output_dir)

    def _generate_header(self, op_def: Dict[str, Any]) -> None:
        """Generate header for an ops base class"""
        template = self.gen_env.get_template('op_base.h.j2')
        template_data = {
            'op_name': op_def['opName'],
        }
        generated_str = template.render(**template_data)
        with open(os.path.join(self.output_dir,
        f"{self._to_snake_case(op_def['opName'])}.h"), 'w', encoding='utf-8') as f:
            f.write(generated_str)

    def _generate_source(self, op_def: Dict[str, Any]) -> None:
        """Generate source for an ops base class"""
        template = self.gen_env.get_template('op_base.cc.j2')
        template_data = {
            'op_name': op_def['opName'],
        }
        generated_str = template.render(**template_data)
        with open(os.path.join(self.output_dir,
        f"{self._to_snake_case(op_def['opName'])}.cc"), 'w', encoding='utf-8') as f:
            f.write(generated_str)
