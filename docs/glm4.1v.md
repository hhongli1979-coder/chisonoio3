# GLM4 vLLM+MindSpore 推理指南

<p align="left">
</p>

## 目录

- [模型介绍](#模型介绍)
- [快速开始](#快速开始)
- [声明](#声明)

## 模型介绍

GLM-4 是由智谱AI（Zhipu AI）联合清华大学团队于2024年推出的新一代通用大语言模型（Large Language Model, LLM）系列。作为GLM系列的第四代产品，GLM-4在性能、功能、多模态能力、长文本处理和智能体（Agent）支持等方面实现了全面升级，旨在对标国际顶尖模型（如GPT-4），并推动中国大模型技术的发展。

## 快速开始

当前支持的硬件为Atlas 800T A2/Atlas 300I Duo服务器

### 下载模型权重
执行以下命令为自定义下载路径`/home/GLM-4-9B-0414-gs-A8W8`添加白名单：

```shell
export HUB_WHITE_LIST_PATHS=/home/GLM-4-9B-0414-gs-A8W8
```

> `/home/GLM-4-9B-0414-gs-A8W8` 可修改为自定义路径，需同步修改后续操作中的下载路径，并确保该路径有足够的磁盘空间。

执行以下 Python 脚本从魔乐社区下载 MindSpore版本的GLM4 权重及文件至指定路径`/home/GLM-4-9B-0414-gs-A8W8`

```python
from openmind_hub import snapshot_download

snapshot_download(
    repo_id="MindSpore-Lab/GLM-4-9B-0414-gs-A8W8",
    local_dir="/home/GLM-4-9B-0414-gs-A8W8",
    local_dir_use_symlinks=False
)
```

### 下载镜像

执行以下 Shell 命令，拉取MindSpore GLM4 推理容器镜像：

```sh
docker pull hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.1.0-aarch64-300I-Duo-mindspore2.7-openeuler24.03-lts-sp2-20251027
```

### 创建并进入容器

执行以下命令创建容器,name设置为glm4：

```sh
docker run --privileged  --name=glm4 --net=host \
   --device=/dev/davinci0 \
   --device=/dev/davinci1 \
   --device=/dev/davinci2 \
   --device=/dev/davinci3 \
   --device=/dev/davinci_manager \
   --device=/dev/hisi_hdc \
   --device /dev/devmm_svm \
   -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
   -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
   -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
   -v /usr/local/sbin:/usr/local/sbin \
   -v /etc/hccn.conf:/etc/hccn.conf \
   -v /home:/home \
   -it hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.1.0-aarch64-300I-Duo-mindspore2.7-openeuler24.03-lts-sp2-20251027 bash
```

进入容器，后续所有操作均在容器内操作

```
docker exec -it glm4 bash
```

### 执行推理服务

```shell
bash run.sh
```

注：需要将model_path替换为真实的权重路径。

参考命令如下：

```shell
export VLLM_MS_MODEL_BACKEND=MindFormers
export MS_ENABLE_LCCL=off
export MS_ALLOC_CONF=enable_vmm:true
export MS_ENABLE_INTERNAL_BOOST=off
vllm-mindspore serve /home/GLM-4-32B-0414-gs-A8W8/ --trust_remote_code --tensor_parallel_size=4 --max-num-seqs=256 --block-size=128 --gpu-memory-utilization=0.7 --max_model_len=32768 --max-num-batched-tokens=16384 --no-enable-prefix-caching >& log.txt
```

### 发送服务请求

```shell
curl http://localhost:8000/v1/completions     -H "Content-Type: application/json"     -d '{
        "model": "/home/GLM-4-32B-0414-gs-A8W8/",
        "prompt": "介绍下北京故宫博物院",
        "max_tokens": 100,
        "temperature": 0
    }'
```

### 返回结果如下：

```shell

```
