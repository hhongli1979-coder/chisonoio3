#!/bin/bash

versioninfo_keyword="www.apache.org"
versioninfo_full=$(cat <<EOF
#!/usr/bin/env python3
# encoding: utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
# Copyright 2024 The vLLM team.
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
# ============================================================================

EOF
)
file_list="$1"

if [[ ! -f "$file_list" ]]; then
    echo "文件列表 '$file_list' 不存在"
    exit 1
fi

while IFS= read -r file; do
    if grep -qF "$versioninfo_keyword" "$file"; then
        echo "文件 '$file' 已包含 versioninfo，跳过"
    else
        echo "文件 '$file' 不包含 versioninfo，添加到头部"
        { echo "$versioninfo_full"; cat "$file"; } > temp && mv temp "$file"
    fi
done < "$file_list"
