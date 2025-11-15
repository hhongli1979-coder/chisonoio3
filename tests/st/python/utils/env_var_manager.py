# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 Huawei Technologies Co., Ltd.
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

import os
import sys
from typing import Optional

import psutil


class EnvVarManager:

    def __init__(self):
        self._original_env: dict[str, Optional[str]] = {}
        self._managed_vars: dict[str, str] = {}

    def set_env_var(self, var_name: str, value: str) -> None:
        """Set environment variable and record original value."""
        # Record original values corresponding to var_name, None if not exist.
        if var_name not in self._original_env:
            self._original_env[var_name] = os.environ.get(var_name)

        os.environ[var_name] = value
        self._managed_vars[var_name] = value

    def unset_env_var(self, var_name: str) -> None:
        """Unset environment variable with original value."""
        if var_name not in self._original_env:
            raise ValueError(
                f"Variable {var_name} was not set by this manager")

        original_value = self._original_env[var_name]
        if original_value is not None:
            os.environ[var_name] = original_value
        else:
            if var_name in os.environ:
                del os.environ[var_name]

        del self._original_env[var_name]
        del self._managed_vars[var_name]

    def unset_all(self) -> None:
        """Unset all environment variables with original values."""
        for var_name in list(self._managed_vars.keys()):
            self.unset_env_var(var_name)

    def get_managed_vars(self) -> dict[str, str]:
        """get all managered variables."""
        return self._managed_vars.copy()

    def setup_ai_environment(self, env_vars: dict[str, str]) -> None:
        """Set ai environment by given values."""
        # Insert mindformers to PYTHONPATH.
        mindformers_path =\
            "/home/jenkins/mindspore/testcases/testcases/tests/mindformers"

        if mindformers_path not in sys.path:
            sys.path.insert(0, mindformers_path)

        current_pythonpath = os.environ.get("PYTHONPATH", "")
        if current_pythonpath:
            if mindformers_path not in current_pythonpath:
                os.environ[
                    "PYTHONPATH"] = f"{mindformers_path}:{current_pythonpath}"
        else:
            os.environ["PYTHONPATH"] = mindformers_path

        os.environ['TOKENIZERS_PARALLELISM'] = 'False'
        # Update environments.
        for var_name, value in env_vars.items():
            self.set_env_var(var_name, value)


from functools import wraps
from typing import Dict, Callable, Any, Union
def set_environment_variables(env_vars: Dict[str, Union[str, None]]):
    """
    装饰器：在方法运行前设置指定的环境变量

    Args:
        env_vars: 环境变量字典，键为变量名，值为变量值（None表示删除该变量）

    Returns:
        装饰器函数
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Insert mindformers to PYTHONPATH.
            mindformers_path = \
                "/home/jenkins/mindspore/testcases/testcases/tests/mindformers"
            if mindformers_path not in sys.path:
                sys.path.insert(0, mindformers_path)

            current_pythonpath = os.environ.get("PYTHONPATH")
            if current_pythonpath:
                new_pythonpath = ':'.join((mindformers_path, current_pythonpath))
            else:
                new_pythonpath = mindformers_path

            env_vars.setdefault("PYTHONPATH", new_pythonpath)

            # 保存原始环境变量
            original_env = {}
            for key, value in env_vars.items():
                original_env[key] = os.environ.get(key)

            try:
                # 设置新的环境变量
                for key, value in env_vars.items():
                    if value is None:
                        # 如果值为None，则删除该环境变量
                        if key in os.environ:
                            del os.environ[key]
                    else:
                        os.environ[key] = value

                # 执行被装饰的函数
                return func(*args, **kwargs)

            finally:
                # 恢复原始环境变量
                for key, original_value in original_env.items():
                    if original_value is None:
                        # 如果原始值为None，说明该变量原本不存在
                        if key in os.environ:
                            del os.environ[key]
                    else:
                        os.environ[key] = original_value

        return wrapper

    return decorator