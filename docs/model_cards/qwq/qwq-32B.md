# Qwen2.5-32B Atlas 300I Duo vLLM+MindSpore 推理指南
- [Qwen2.5-32B Atlas 300I Duo vLLM+MindSpore 推理指南](#Qwen2.5-32b-atlas-300i-duo-vllmmindspore-推理指南)
  - [下载模型权重](#下载模型权重)
    - [注意事项](#注意事项)
  - [开源镜像一键部署](#开源镜像一键部署)
    - [启动镜像命令](#启动镜像命令)
    - [一键部署](#一键部署)
  - [自行搭建环境并部署](#自行搭建环境并部署)
    - [运行环境准备](#运行环境准备)
      - [MindSpore](#mindspore)
      - [MindFormers](#mindformers)
      - [vLLM](#vllm)
      - [MSAdapter （安装前一定一定要卸载torch）](#msadapter-安装前一定一定要卸载torch)
      - [vllm-mindspore](#vllm-mindspore)
    - [服务化部署](#服务化部署)
  - [执行推理请求测试](#执行推理请求测试)
  - [附录](#附录)


## 下载模型权重

从 [https://huggingface.co/Qwen/QwQ\-32B/tree/main](https://huggingface.co/Qwen/QwQ-32B/tree/main) 上下载模型权重

下面以下载到`/home/ckpt/QwQ-32B` 目录为例。

### 注意事项：

* 将 `/home/ckpt/QwQ/config.json` 修改中 `"torch_dtype": "float16",`
* `/home/ckpt/QwQ-32B` 可修改为自定义路径，确保该路径有足够的磁盘空间（约 62GB）。
* 下载时间可能因网络环境而异，建议在稳定的网络环境下操作。


## 开源镜像一键部署

可使用以下命令拉取镜像。

```shell
# aarch64
docker pull hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.1.0-aarch64-300I-Duo-mindspore2.7-openeuler24.03-lts-sp2

# x86_64
docker pull hub.oepkgs.net/oedeploy/openeuler/x86_64/intelligence_boom:0.1.0-x86_64-300I-Duo-mindspore2.7-openeuler24.03-lts-sp2
```

注：目前镜像基于vllm-0.9.1分支构建

### 启动镜像命令

假设您的NPU设备安装在/dev/davinci[0-3]上，并且您的NPU驱动程序安装在/usr/local/Ascend上(以aarch64为例)：

```shell
docker run
--name QWQ-32b \
--device /dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device /dev/davinci_manager \
--device /dev/devmm_svm \
--device /dev/hisi_hdc \
--network host \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-it hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.1.0-aarch64-300I-Duo-mindspore2.7-openeuler24.03-lts-sp2 \
/bin/bash
```

### 一键部署
镜像内已预置了一键部署脚本，通过'bash run_qwq.sh'即可一键部署。

## 自行搭建环境并部署
### 运行环境准备

QwQ\-32B Atlas 300I Duo推理至少需要一台4芯机器。下面将以 TP4 为例，介绍如何拉起 QwQ\-32B 服务。

当前代码仓配套如下表所示

|代码仓|代码仓地址|0.9.1配套分支|
|---|---|---|
|mindspore|[https://gitee.com/mindspore/mindspore.git](https://gitee.com/mindspore/mindspore.git)|br_infer_iter|
|vllm|[https://github.com/vllm\-project/vllm.git](https://github.com/vllm-project/vllm.git)|tag： v0.9.1|
|MSAdapter|[https://git.openi.org.cn/OpenI/MSAdapter.git](https://git.openi.org.cn/OpenI/MSAdapter.git)|master|
|vllm mindspore|[https://gitee.com/mindspore/vllm\-mindspore.git](https://gitee.com/mindspore/vllm-mindspore.git)|br_infer_boom|

请自行准备好python3.11环境以及CANN包（参考）。
可按照以上表格依次安装各个仓库（在安装MSAdapter前需卸载torch），也可以使用附录脚本进行安装，命令如下:

```
bash install.sh /path/to/Milan_C22_20250508/ascend-toolkit/latest/   //CANN包目录
```




### 服务化部署

使用如下脚本直接部署：

```shell
unset vLLM_MODEL_BACKEND

export MS_ENABLE_LCCL=off

export HCCL_OP_EXPANSION_MODE=AIV
export DEVICE_NUM_PER_NODE=4


export HCCL_OP_EXPANSION_MODE="AI_CPU"

export GLOG_v=3

export MS_SUBMODULE_LOG_v="{ANALYZER:2,OPTIMIZER:2,PARSER:2,PRE_ACT:2,INTERNAL_KERNEL:2}"


# 310P 新增
export MS_ENABLE_INTERNAL_BOOST=off
export MS_ENABLE_TRACE_MEMORY=off

export MS_DEV_RUNTIME_CONF="only_local_comm:true"
export MS_NODE_TIMEOUT=300


export MS_ALLOC_CONF=enable_vmm:true

export ASCEND_CHIP_TYPE=310p

export MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST=RmsNormQuant


vllm-mindspore serve "/home/ckpt/QwQ/" --trust_remote_code --tensor_parallel_size=4 --max-num-seqs=256 --block-size=128 --gpu-memory-utilization=0.5 --max_model_len=4096 --max-num-batched-tokens=4096 --max-model-len=8192 --distributed-executor-backend=ray --swap-space=0 --no-enable-prefix-caching 2>&1 | tee log.txt
```

参数含义可参考 [vLLM参数](https://docs.vllm.ai/en/latest/cli/index.html)

## 执行推理请求测试

执行以下命令发起流式推理请求：  
（model项应该设置为和启动服务时的 model 项一致）

```cpp
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/ckpt/QwQ",
    "prompt": "Mindspore is",
    "max_tokens": 120,
    "temperature": 0
  }'
```

## 附录
安装脚本install.sh：

```
#!/bin/bash

# set -e: Exit immediately if a command exits with a non-zero status.
# set -o pipefail: The return value of a pipeline is the status of the last command to exit with a non-zero status.
set -e
set -o pipefail

# --- Color Definitions for Logging ---
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# --- Script Configuration ---
MS_WHL_URL="https://repo.mindspore.cn/mindspore/mindspore/version/202508/20250804/br_infer_iter_20250804031508_cad49aa94b7e5236a85ccd5130afa5bc3a56b440_newest/unified/aarch64/mindspore-2.7.0-cp311-cp311-linux_aarch64.whl"
MS_WHL_NAME=$(basename "$MS_WHL_URL")
VLLM_REPO="https://github.com/vllm-project/vllm.git"
VLLM_VERSION="v0.9.1"
MSADAPTER_REPO="https://git.openi.org.cn/OpenI/MSAdapter.git"
VLLM_MS_REPO="https://gitee.com/mindspore/vllm-mindspore.git"
VLLM_MS_BRANCH="br_infer_boom"

# --- Argument and Dependency Checks ---

# Check for CANN path argument
CANN_PATH=$1
if [ -z "$CANN_PATH" ]; then
    echo -e "${RED}错误: 请提供 CANN 工具包的安装路径作为第一个参数。${NC}"
    echo -e "用法: $0 /path/to/your/CANN/toolkit"
    exit 1
fi

if [ ! -d "$CANN_PATH" ]; then
    echo -e "${RED}错误: 提供的 CANN 路径 '$CANN_PATH' 不是一个有效的目录。${NC}"
    exit 1
fi

# Check for required commands
for cmd in git python3 wget; do
    if ! command -v $cmd &> /dev/null; then
        echo -e "${RED}错误: 命令 '$cmd' 未找到，请先安装它。${NC}"
        exit 1
    fi
done

# Check for Python version
if ! python3 --version 2>&1 | grep -q "3.11"; then
    echo -e "${YELLOW}警告: 未检测到 Python 3.11。请确保您当前环境的 'python3' 指向 Python 3.11。${NC}"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# --- Installation Steps ---

# Create a workspace directory to keep things tidy
mkdir -p vllm_ms_workspace
cd vllm_ms_workspace
WORKSPACE_DIR=$(pwd)

echo -e "\n${BLUE}===========================================${NC}"
echo -e "${BLUE}步骤 1/4: 安装 MindSpore 及其依赖...${NC}"
echo -e "${BLUE}===========================================${NC}"

# 1.1 Install MindSpore
if ! pip show mindspore &> /dev/null; then
    if [ ! -f "./$MS_WHL_NAME" ]; then
        echo "正在下载 MindSpore wheel 包..."
        wget -q --show-progress --no-check-certificate "$MS_WHL_URL"
    else
        echo -e "${GREEN}MindSpore wheel 包 '$MS_WHL_NAME' 已存在, 跳过下载。${NC}"
    fi
    echo "正在安装 MindSpore..."
    pip install "./$MS_WHL_NAME"
else
    echo -e "${GREEN}MindSpore 已安装, 跳过。${NC}"
fi

# 1.2 Install te and hccl
if ! pip show te &> /dev/null; then
    TE_WHL=$(find "$CANN_PATH" -name "te-*-py3-none-any.whl" | head -n 1)
    if [ -z "$TE_WHL" ]; then echo -e "${RED}错误: 未能在 '$CANN_PATH' 中找到 te 的 wheel 包。${NC}"; exit 1; fi
    echo "正在安装 te: $TE_WHL"
    pip install "$TE_WHL"
else
    echo -e "${GREEN}te 包已安装, 跳过。${NC}"
fi

if ! pip show hccl &> /dev/null; then
    HCCL_WHL=$(find "$CANN_PATH" -name "hccl-*-py3-none-any.whl" | head -n 1)
    if [ -z "$HCCL_WHL" ]; then echo -e "${RED}错误: 未能在 '$CANN_PATH' 中找到 hccl 的 wheel 包。${NC}"; exit 1; fi
    echo "正在安装 hccl: $HCCL_WHL"
    pip install "$HCCL_WHL"
else
    echo -e "${GREEN}hccl 包已安装, 跳过。${NC}"
fi

echo -e "${GREEN}MindSpore 及其依赖安装检查完成。${NC}"


echo -e "\n${BLUE}===========================================${NC}"
echo -e "${BLUE}步骤 2/4: 安装 vLLM (空设备模式)...${NC}"
echo -e "${BLUE}===========================================${NC}"

if [ ! -d "vllm" ]; then
    echo "正在克隆 vLLM 仓库..."
    git clone "$VLLM_REPO"
else
    echo -e "${GREEN}vLLM 仓库已存在, 跳过克隆。${NC}"
fi
cd vllm
echo "确保 vLLM 仓库在版本 $VLLM_VERSION..."
git checkout "$VLLM_VERSION" > /dev/null 2>&1

if ! pip show vllm &> /dev/null; then
    echo "正在安装 vllm..."
    export VLLM_TARGET_DEVICE=empty
    pip install .
else
    echo -e "${GREEN}vllm 包已安装, 跳过。${NC}"
fi

cd "$WORKSPACE_DIR"
echo -e "${GREEN}vLLM 安装检查完成。${NC}"


echo -e "\n${BLUE}===========================================${NC}"
echo -e "${BLUE}步骤 3/4: 安装 MSAdapter...${NC}"
echo -e "${BLUE}===========================================${NC}"

# Note: The package name for MSAdapter after installation might be 'msadapter'.
# Adjust 'pip show msadapter' if the actual package name is different.
if ! pip show msadapter &> /dev/null; then
    if [ ! -d "MSAdapter" ]; then
        echo "正在克隆 MSAdapter 仓库..."
        git clone "$MSADAPTER_REPO"
    else
        echo -e "${GREEN}MSAdapter 仓库已存在, 跳过克隆。${NC}"
    fi
    cd MSAdapter
    echo -e "${YELLOW}重要: 正在卸载 PyTorch (如果存在) 以安装 MSAdapter...${NC}"
    pip uninstall -y torch torchvision torchaudio || echo "PyTorch 未安装, 无需卸载。"
    echo "正在安装 MSAdapter..."
    python3 setup.py install
    cd "$WORKSPACE_DIR"
else
    echo -e "${GREEN}MSAdapter 已安装, 跳过。${NC}"
fi
echo -e "${GREEN}MSAdapter 安装检查完成。${NC}"


echo -e "\n${BLUE}===========================================${NC}"
echo -e "${BLUE}步骤 4/4: 安装 vllm-mindspore...${NC}"
echo -e "${BLUE}===========================================${NC}"

# Note: pip normalizes names, so vllm_mindspore becomes vllm-mindspore
if ! pip show vllm-mindspore &> /dev/null; then
    if [ ! -d "vllm-mindspore" ]; then
        echo "正在克隆 vllm-mindspore 仓库..."
        git clone "$VLLM_MS_REPO" -b "$VLLM_MS_BRANCH"
    else
        echo -e "${GREEN}vllm-mindspore 仓库已存在, 跳过克隆。${NC}"
    fi
    cd vllm-mindspore
    echo "正在安装 vllm-mindspore..."
    pip install .
    cd "$WORKSPACE_DIR"
else
    echo -e "${GREEN}vllm-mindspore 包已安装, 跳过。${NC}"
fi
echo -e "${GREEN}vllm-mindspore 安装检查完成。${NC}"

echo -e "\n${GREEN}安装其他依赖${NC}"
pip uninstall -y transformers
pip install transformers==4.51.3
pip install numba

echo -e "\n${GREEN}===========================================${NC}"
echo -e "${GREEN}🎉 所有依赖已成功安装或确认已存在!${NC}"
echo -e "${GREEN}===========================================${NC}"
```
