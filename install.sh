#!/bin/bash

set -e

find_and_clean() {
    # 获取是否是清理模式
    local clean_mode=$1

    # 检查 /workspace 目录
    if [ -d "/workspace" ]; then
        echo "Warning: /workspace directory exists."
        if [ "$clean_mode" = "true" ]; then
            echo "Cleaning /workspace directory..."
            rm -rf /workspace/vllm
            rm -rf /workspace/MSAdapter
            rm -rf /workspace/vllm-mindspore
            rm -rf /workspace/golden-stick
            rm -rf /workspace/mindformers
            echo "/workspace directory has been cleaned."
        fi
    fi

    # 检查 Python 的 site-packages 目录
    local keywords=("mindformers" "research")
    local python_paths=$(python3 -c "import site; print(site.getsitepackages())" | tr -d "[]'")

    for path in $(echo "$python_paths" | tr "," "\n"); do
        [ -d "$path" ] || continue
        for keyword in "${keywords[@]}"; do
            for dir in $(find "$path" -type d -name "*$keyword*" 2>/dev/null); do
                echo "Warning: Found related directory -> $dir"
                if [ "$clean_mode" = "true" ]; then
                    echo "Cleaning directory -> $dir"
                    rm -rf "$dir"
                fi
            done
        done
    done
}

clean_mode=$([ "$1" == "clean" ] && echo "true" || echo "false")
find_and_clean "$clean_mode"

mkdir -p /workspace

# 1. 安装vllm
cd /workspace
git clone https://github.com/vllm-project/vllm.git -b v0.6.6.post1
cd vllm
export VLLM_TARGET_DEVICE=empty
pip install .
pip uninstall torch torchvision -y

# 2. 安装msadapter
cd /workspace
git clone https://git.openi.org.cn/OpenI/MSAdapter.git
cd MSAdapter
python setup.py install

# 3. 安装mindformers
cd /workspace
git clone https://gitee.com/mindspore/mindformers.git -b br_infer_deepseek_os
cd mindformers
bash build.sh
pip install output/*.whl

# 4. 安装mindspore
# 参考 https://repo.mindspore.cn/mindspore/mindspore/version/202503/20250304/
# 下载br_infer_deepseek_os分支对应最新的每日构建包即可
PYTHON_VERSION=$(python -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')")
BASE_URL="https://repo.mindspore.cn/mindspore/mindspore/version/202503/20250304/br_infer_deepseek_os_20250304233808_4011166933d7e6230601ac1ad07bfe1a8329541d/unified/aarch64/mindspore-2.5.0-cp311-cp311-linux_aarch64.whl"
pip install "$(echo "$BASE_URL" | sed "s/cp311/$PYTHON_VERSION/g")"

# 5. 安装golden-stick
git clone https://gitee.com/mindspore/golden-stick.git
cd golden-stick
bash build.sh
pip install output/*.whl

# 6. 安装vllm插件
cd /workspace
git clone http://gitee.com/mindspore/vllm-mindspore.git -b r0.1
cd vllm_mindspore
pip install .

# 7. protobuf降版本
pip uninstall protobuf -y
pip install protobuf==3.20.0 -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn