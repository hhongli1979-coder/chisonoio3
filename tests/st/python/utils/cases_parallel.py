# SPDX-License-Identifier: Apache-2.0
import time
from logging import exception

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
import pytest

import ast
import contextlib
import os
import sys
import signal
import psutil
import importlib
import inspect
import subprocess

from types import FunctionType


self_marks = ("onecard", "twocards", "threecards", "fourcards", "fivecards", "sixcards",
              "sevencards")


def tasks_resource_alloc(tasks: list[tuple[int]]) -> list[tuple[str]]:
    """
    Allocate devices, lccl base port, hccl base port to tasks
    according to device requirement of each task.

    For example:
        [(2, "cases_parallel/vllm_task.py::test_1", "test_1.log")]
        ==> [("export ASCEND_RT_VISIBLE_DEVICES=0,1 &&
               export LCAL_COMM_ID=127.0.0.1:10068 && "
              "export HCCL_IF_BASE_PORT=61000 && "
              "pytest -s -v cases_parallel/vllm_task.py::test_1 > test_1.log",
              "test_1.log")]

    Args:
        tasks (list[tuple[int]]): list of tasks. Each task contain 3 elements.
            1. device_req (int): Num of device requirements,
                                 which will occur device_req devices,
                                 device_req ports for lccl,
                                 device_req ports for hccl.
            2. case_desc (str): The case description,
               such as "path_to_case/case.py::target_case".
            3. log_file (str): The logging file path.

    Returns:
        list[tuple[str]]: Append resource environment to the task commands.
    """
    device_limit = 8
    device_base = 0
    lccl_base_port = 10068
    hccl_base_port = 61000

    out_tasks: list[tuple[str]] = []
    for task in tasks:
        assert len(task) == 3
        resource_req, task_case, log_file = task
        if not isinstance(resource_req, int):
            raise TypeError(
                "First argument of task should be a int or str, but got %s!",
                str(type(resource_req)))

        device_str = ",".join([
            str(d) for d in range(device_base, device_base + resource_req)
        ])
        lccl_str = f"127.0.0.1:{lccl_base_port}"
        '''
        env_var = os.environ.copy()
        env_var.update({
            "ASCEND_RT_VISIBLE_DEVICES": f"{device_str}",
            "LCAL_COMM_ID": f"{lccl_str}",
            "HCCL_IF_BASE_PORT": f"{hccl_base_port}"
        })

        out_tasks.append((env_var, task_case, log_file))

        '''
        commands = [
            f"export ASCEND_RT_VISIBLE_DEVICES={device_str}",
            f"export LCAL_COMM_ID={lccl_str}",
            f"export HCCL_IF_BASE_PORT={hccl_base_port}"
        ]

        device_base += resource_req
        lccl_base_port += resource_req
        hccl_base_port += resource_req

        commands.append(f"pytest -s -v {task_case} > {log_file}")
        out_tasks.append((" && ".join(commands), log_file))

    if device_base > device_limit:
        raise ValueError(
            "Total require device %d exceeding resource limits %d !",
            device_base, device_limit)

    return out_tasks


def cleanup_subprocesses() -> None:
    """Cleanup all subprocesses raise by main test process."""
    cur_proc = psutil.Process(os.getpid())
    children = cur_proc.children(recursive=True)
    for child in children:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)


class Generator:
    def __init__(self):
        self.output_file = None
        self.origin_env = os.environ.copy()

    @staticmethod
    def min_groups(arr, capacity=8):
        # 首先将数组从大到小排序
        arr_sorted = sorted(arr, key=lambda x: x[0], reverse=True)
        groups = []  # 每个组当前的和
        group_contents = []  # 存储每个组的元素内容

        for info in arr_sorted:
            num = info[0]
            # 检查现有的组中是否有能容纳当前数字的
            found = False
            for i in range(len(groups)):
                if groups[i] + num <= capacity:
                    groups[i] += num
                    group_contents[i].append(info)
                    found = True
                    break
            # 如果没有找到能容纳的组，则新建一个组
            if not found:
                groups.append(num)
                group_contents.append([info])

        return group_contents

    def find_test_files(self, directory):
        """
        搜索指定目录下以'test_'开头，以'.py'结尾的文件

        Args:
            directory (str): 要搜索的目录路径

        Returns:
            list: 符合条件的文件路径列表
        """
        card_map = {
            f"{self_marks[0]}": 1,
            f"{self_marks[1]}": 2,
            f"{self_marks[2]}": 3,
            f"{self_marks[3]}": 4,
            f"{self_marks[4]}": 5,
            f"{self_marks[5]}": 6,
            f"{self_marks[6]}": 7
        }

        tests_info = []
        # 遍历目录及其子目录
        for root, dirs, files in os.walk(directory):
            for file in files:
                # 检查文件名是否以'test_'开头且以'.py'结尾
                if (not file.startswith('test_')) and file.endswith('.py'):
                    # 拼接完整路径并添加到结果列表
                    full_path = os.path.join(root, file)
                    # 搜素文件中以test_开头的方法，并实例化,返回函数名
                    # functions_name = self.find_and_instantiate_test_functions(full_path)
                    functions_name = self.find_module_level_test_methods(full_path)
                    # get relative path
                    work_dir = os.getcwd()
                    relative_path = os.path.normpath(os.path.relpath(full_path, work_dir))
                    # get marks for each function
                    module_name = relative_path.split('.')[0].replace('/', '.')
                    # print(f"module_name: {module_name}")
                    # print(f"functions_name: {functions_name}")
                    for func_name in functions_name:
                        marks = self.get_module_pytest_marks(module_name, func_name)
                        # 筛选出包含self_marks标签的用例
                        card_mark = list(set(marks) & set(self_marks))
                        if len(card_mark) == 1:
                            card_num = card_map[card_mark[0]]
                            node_id = relative_path + "::" + func_name
                            log_name = node_id.split('/')[-1].replace(".py::", '_') + '.log'
                            tests_info.append((card_num, node_id, log_name))
        return tests_info

    def find_and_instantiate_test_functions(self) -> dict:
        """
        搜索指定脚本文件中以 test_ 开头的函数，并实例化后返回这些实例

        参数:
            file_path: Python 脚本文件的路径

        返回:
            包含所有以 test_ 开头的函数实例的列表
        """
        # 加载模块
        module_name = "test_module"
        spec = importlib.util.spec_from_file_location(module_name, self.output_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载模块: {self.output_file}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        # 查找所有以 test_ 开头的函数
        functions_obj = dict()
        for name, obj in inspect.getmembers(module):
            if (name.startswith('test_') and
                    isinstance(obj, FunctionType) and
                    inspect.isfunction(obj)):
                functions_obj.setdefault(name, obj)

        # 实例化函数（对于函数来说，实例化意味着创建可调用对象）
        # 这里我们直接返回函数对象，因为函数本身已经是可调用的
        # 如果需要创建类的实例，需要额外判断是否为类
        return functions_obj

    @staticmethod
    def find_module_level_test_methods(filename):
        """只查找模块级别的test_函数"""
        with open(filename, 'r', encoding='utf-8') as file:
            tree = ast.parse(file.read(), filename=filename)

        test_methods = []

        # 直接遍历模块的主体
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'):
                test_methods.append(node.name)

        return test_methods

    @staticmethod
    def get_module_pytest_marks(module_name, function_name):
        """获取模块级别的pytestmark"""
        try:
            module = importlib.import_module(module_name)
            func = getattr(module, function_name)
            # module = __import__(module_name, fromlist=[function_name])
            # func = getattr(module, function_name)
            if hasattr(func, 'pytestmark'):
                return [mark.name for mark in func.pytestmark]
            else:
                return []
        except ImportError:
            return []

    '''
    def run_cases(self, tests_info):
        """
        generate cases groups.
        1. the sum of card number is no more than 8
        2. the number of group is as least as possible
        """
        group_contents = self.min_groups(tests_info)
        print(f"\ngroup_contents: {group_contents}\n")

        # 创建并启动计时器进程

        for per_group in group_contents:
            cases_parallel = CasesParallel()
            cases_parallel.run_tasks(per_group)
            print("run completed")

    '''

    def generate_parallel_cases(self, tests_info):
        """
        generate cases groups.
        1. the sum of card number is no more than 8
        2. the number of group is as least as possible
        """
        group_contents = self.min_groups(tests_info)
        print(f"\ngroup_contents: {group_contents}\n")

        """generate cases"""
        error_info_parallel_cases = ""

        import time

        test_content = ("import os\n"
                        "from multiprocessing.pool import Pool\n"
                        "import pytest\n"
                        "from tests.st.python.utils.cases_parallel import cleanup_subprocesses, tasks_resource_alloc\n"
                        "\n"
                        "\n"
                        "def teardown_function():\n"
                        "    cleanup_subprocesses()\n"
                        "\n"
                        "\n"
                        "def run_command(command_info):\n"
                        "    cmd, log_path = command_info\n"
                        "    ret = os.system(cmd)\n"
                        "    return ret, log_path\n"
                        "\n"
                        "\n"
                        "def check_results(commands, results):\n"
                        "    error_idx = [_ for _ in range(len(results)) if results[_][0] != 0]\n"
                        "    for idx in error_idx:\n"
                        "        print(f\"testcase {commands[idx]} failed. Please check log {results[idx][1]}.\")\n"
                        "        os.system(f\"grep -E \'ERROR|error|Error\' {results[idx][1]} -C 5\")\n"
                        "    assert error_idx == []\n"
                        "\n"
                        "\n"
                        "def run_tasks(cases):\n"
                        "    commands = tasks_resource_alloc(cases)\n"
                        "    with Pool(len(commands)) as pool:\n"
                        "        results = list(pool.imap(run_command, commands))\n"
                        "    check_results(commands, results)\n"
                        "\n"
                        "\n"
                        )

        for i, per_group in enumerate(group_contents):
            print(f"iter: {i}. per_group: {per_group}\n")

            test_content += (f"def test_cases_parallel_part{i}():\n"
                             f"    cases = [\n")

            for case in per_group:
                test_content += f"        ({case[0]}, '{case[1]}', '{case[2]}'),\n"

            test_content += (f"    ]\n"
                             f"    run_tasks(cases)\n")
        print(f"\n======================test_content========================\n"
              f"{test_content}\n"
              f"============================================================\n", flush=True)

        self.output_file = 'cases_generated.py'
        # 写入文件
        with open(self.output_file, 'w', encoding='utf-8') as f:
            f.write(test_content)

    def run_generated_cases(self):
        """run generated cases"""
        # self.output_file = "cases_generated_manually.py"
        tests_name = self.find_module_level_test_methods(self.output_file)
        # tests_name = [f"test_cases_parallel_part{i}" for i in range(5)]

        print(f"origin_env: {self.origin_env}")

        for i, test_name in enumerate(tests_name):
            time_start = time.time()
            print(f"iter: {i} test_name: {test_name} starts", flush=True)

            try:
                ret = subprocess.run([
                    "pytest",
                    "-v",
                    "--cache-clear",
                    # '--tb=short',
                    f"{self.output_file + '::' + test_name}"
                ], capture_output=True, text=True, timeout=800, env=self.origin_env)
                # stdout, stderr = ret.communicate(timeout=600)
                print(f"iter: {i} test_name: {test_name} ends successfully with cost time: {time.time() - time_start}s",
                      flush=True)
                print(f"ret.returencode:{ret.returncode}", flush=True)
                cleanup_subprocesses()
                time.sleep(30)
                if ret.returncode != 0:
                    print(ret.stdout)
                    return False
            except subprocess.TimeoutExpired as e:
                print(f"iter: {i} test_name: {test_name} ends failed with cost time: {time.time() - time_start}s",
                      flush=True)
                print(f"e.cmd: {e.cmd}", flush=True)
                print(f"e.timeout: {e.timeout}", flush=True)
                if hasattr(e, 'stdout') and e.stdout:
                    output = e.stdout.decode('utf-8') if isinstance(e.stdout, bytes) else e.stdout
                    print(f"已捕获输出:\n{output}", flush=True)
                if hasattr(e, 'stderr') and e.stderr:
                    error = e.stderr.decode('utf-8') if isinstance(e.stderr, bytes) else e.stderr
                    print(f"已捕获错误:\n{error}", flush=True)
                # timeout, cleanup subprocesses before return False
                cleanup_subprocesses()
                time.sleep(30)
                return False

        return True
