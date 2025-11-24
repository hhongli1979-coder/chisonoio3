"""
code generator for aten custom operator.
"""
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
import re

def get_namespace(code_file, func_name):
    """
    Extract the namespace of a specified function from a code file
    :param code_file: Path to the code file
    :param func_name: Name of the function to find
    :return: Namespace string, empty string if not found
    """
    with open(code_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # Find function definition
    pattern = r'\b\w+(?:<[^>]+>)?\s+(' + re.escape(func_name) + r')\s*\('
    match = re.search(pattern, content)
    if not match:
        print(f"Function {func_name} not found")
        return ""

    func_pos = match.start()
    lines = content[:func_pos].split('\n')
    all_namespaces = []
    for i, line in enumerate(lines):
        ns_start_match = re.search(r'\s*namespace\s+(\w+)\s*\{?', line)
        if ns_start_match:
            ns_name = ns_start_match.group(1)
            all_namespaces.append((i, 'start', ns_name))

        for char in line:
            if char == '{':
                all_namespaces.append((i, 'open', None))
            elif char == '}':
                all_namespaces.append((i, 'close', None))

    namespaces = []
    open_cnt = 0
    for _, event_type, value in all_namespaces:
        if event_type == 'start':
            namespaces.append(value)
        elif event_type == 'open':
            open_cnt += 1
        elif event_type == 'close':
            open_cnt -= 1
            namespaces = namespaces[:open_cnt]

    namespace_str = '::'.join(namespaces) if namespaces else ''
    return namespace_str

def get_func_param(code_file, func_name):
    """
    Extract parameter types from function definition
    :param code_file: Path to the code file
    :param func_name: Name of the function to extract parameters from
    :return: List of parameter types
    """
    # Read file content
    with open(code_file, 'r', encoding='utf-8') as f:
        content = f.read()

    pattern = r'\b\w+(?:<[^>]+>)?\s+(' + re.escape(func_name) + r')\s*\(([^)]+)\)'
    match = re.search(pattern, content)
    if not match:
        print(f"Function {func_name} not found")
        return []

    params_str = match.group(2)
    param_types = []
    params = []
    depth = 0
    current_param = ""
    for char in params_str:
        if char == ',' and depth == 0:
            params.append(current_param.strip())
            current_param = ""
        else:
            if char in '<[':
                depth += 1
            elif char in ']>':
                depth -= 1
            current_param += char
    if current_param.strip():
        params.append(current_param.strip())

    for param in params:
        type_match = re.match(r'(.+?)\s+(?:&|\*|\*&)?\s*\w+(?:\s*=.*)?$', param)
        if type_match:
            param_type = type_match.group(1).strip().strip("&")
            param_types.append(param_type)
        else:
            param_types.append(param)
    return param_types

def get_func_return_type(code_file, func_name):
    """
    Extract return type from function definition
    :param code_file: Path to the code file
    :param func_name: Name of the function to extract return type from
    :return: Return type string
    """
    # Read file content
    with open(code_file, 'r', encoding='utf-8') as f:
        content = f.read()

    if func_name not in content:
        print(f"Function {func_name} not found or return type could not be extracted")
        return ""

    # Try to match standard C++ function definition format: ReturnType funcName(params)
    func_positions = []
    start = 0
    while True:
        pos = content.find(func_name, start)
        if pos == -1:
            break
        # Check if this is a complete word (not part of a larger identifier)
        if (pos == 0 or not content[pos-1].isalnum() and content[pos-1] != '_') and \
           (pos + len(func_name) >= len(content) or not content[pos + len(func_name)].isalnum()  \
            and content[pos + len(func_name)] != '_'):
            func_positions.append(pos)
        start = pos + 1

    # For each potential function name occurrence, check the surrounding context
    for pos in func_positions:
        # Look backwards to find return type (up to a reasonable limit to avoid excessive scanning)
        search_start = max(0, pos - 500)  # Limit backward search to 500 characters
        context = content[search_start:pos+len(func_name)+50]  # Get surrounding context

        # Try standard function definition
        std_pattern = (
            r'((?:\w+(?:<[^>]*>)?(?:[*&]\s*)?)+(?:::\w+(?:<[^>]*>)?(?:[*&]\s*)?)*)\s+('
            + re.escape(func_name) + r')\s*\('
        )
        match = re.search(std_pattern, context)
        if match:
            return_type = match.group(1).strip()
            return return_type

    logger.error(f"Function {func_name} not found or return type could not be extracted")
    return ""

def generate_aten_custom_code(code_file, op_name, func_name, build_dir="./", backend="Ascend"):
    """
    Generate code for a custom operator function.
    :param code_file: Path to the code file
    :param op_name: Name of the operator (used for class naming)
    :param func_name: Name of the function to generate code for
    :param build_dir: Build directory to store generated code, default is "./"
    :param backend: Backend to generate code for, default is "Ascend"
    :return: Generated code string
    """
    # Get namespace
    namespace_str = get_namespace(code_file, func_name)
    # Get parameter types
    param_types = get_func_param(code_file, func_name)
    # Get return type
    return_type = get_func_return_type(code_file, func_name)

    with open(code_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Build complete function call path (including namespace)
    full_func_name = f"{namespace_str}::{func_name}" if namespace_str else func_name
    args = ", ".join(param_types)
    class_name = "".join([word.capitalize() for word in op_name.split("_")]) + "Operator"
    if return_type == "":
        raise ValueError(f"Return type of function {func_name} is empty, please check the function definition.")
    if return_type != "void":
        call_method = f"{return_type} res = std::apply({full_func_name}, tupleArgs);"
        update_method = "UpdateOpOutput(output, res, stream);"
    else:
        call_method = f"std::apply({full_func_name}, tupleArgs);"
        update_method = ""
    if backend == "Ascend":
        stream_include = "#include <torch_npu/csrc/core/npu/NPUStream.h>"
        wait_method = "(void)c10_npu::getCurrentNPUStream().stream(true);"
    else:
        stream_include = ""
        wait_method = ""
    # Create new generated code content
    generated_code = f"""
#include "include/custom_op_api.h"
{stream_include}

namespace mrt {{
namespace ops {{
using FuncArgs = std::tuple<{args}>;
constexpr size_t N = std::tuple_size_v<FuncArgs>;

class {class_name} : public Operator {{
public:
    {class_name}() = default;
    ~{class_name}() = default;

    OpsErrorCode Launch(const std::vector<const ir::Value *> &inputs, void *workspace, size_t workspaceSize,
                        ir::Value *output, void *stream) {{
        auto tupleArgs = ConvertArgs<FuncArgs>(inputs, std::make_index_sequence<N>());
        {call_method}
        {wait_method}
        {update_method}
        return SUCCESS;
    }}
}};
REGISTER_CUSTOM_OP({op_name}, {class_name});
}}
}}
"""
    generated_code = content + "\n" + generated_code
    file_name, ext = os.path.splitext(os.path.basename(code_file))
    platform = "npu" if backend == "Ascend" else "cpu"
    gen_code_file = os.path.join(build_dir, file_name + f"_mrt_{platform}_custom" + ext)
    with open(gen_code_file, "w", encoding="utf-8") as f:
        f.write(generated_code)

    print(f"Generated file: {gen_code_file}")
    print(f"Function full path: {full_func_name}")
    return gen_code_file
