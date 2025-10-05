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

from typing import Dict, Any
import os

from code_generator import CodeGenerator
from utils import text_wrap
from yaml_utils import safe_load_yaml_from_dir
import constants as C

class OpsDefGenerator(CodeGenerator):
    """Generator for ops td files."""

    def __init__(self):
        """Initialize the generator."""
        super().__init__([C.OPS_DEF_TEMPLATES_DIR], C.OPS_DEF_AUTO_GEN_DIR)
        self.yaml_data = safe_load_yaml_from_dir(C.OPS_DEF_DIR)
        self.gen_env.filters['textwrap'] = text_wrap

    def generate(self, data: Dict[str, Any] = None) -> None:
        ops_def_template = self.gen_env.get_template('ops_def.td.j2')
        op_def_template = self.gen_env.get_template('op_def.td.j2')
        generated_ops_def_str = []
        for op_name, op_data in self.yaml_data.items():
            generated_ops_def_str.append(op_def_template.render(op_name=op_name, op_data=op_data))
        generated_str = ops_def_template.render(ops_def=generated_ops_def_str)
        with open(os.path.join(self.output_dir, "ops_def.td"), 'w', encoding='utf-8') as f:
            f.write(generated_str)
        print(f"Generated ops td file in {self.output_dir} done")



if __name__ == "__main__":
    generator = OpsDefGenerator()
    generator.generate()
