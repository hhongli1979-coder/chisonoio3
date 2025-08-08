# Qwen3-32B vLLM+MindSpore 推理指南

## 目录
- [模型介绍](#模型介绍)
- [快速开始](#快速开始)
- [服务化部署](#服务化部署)
- [声明](#声明)

## 模型介绍


### 下载链接

|  社区  | 下载地址                                                      |
|:----:|:----------------------------------------------------------|
| 魔乐社区 | https://modelers.cn/models/MindSpore-Lab/Qwen3-32B |

### 模型下载

执行以下命令为自定义下载路径 `/home/work/Qwen3-32B` 添加白名单：

```bash
export HUB_WHITE_LIST_PATHS=/home/work/Qwen3-32B
```

执行以下 Python 脚本从魔乐社区下载昇思 MindSpore 版本的 Qwen3-32B 文件至指定路径 `/home/work/Qwen3-32B` 。下载的文件包含模型代码、权重、分词模型和示例代码，占用约 62GB 的磁盘空间：

```bash
pip install openmind_hub
```

```python
from openmind_hub import snapshot_download

snapshot_download(
    repo_id="MindSpore-Lab/Qwen3-32B",
    local_dir="/home/work/Qwen3-32B",
    local_dir_use_symlinks=False
)
```

#### 注意事项：

- `/home/work/Qwen3-32B` 可修改为自定义路径，确保该路径有足够的磁盘空间（约 62GB）。
- 下载时间可能因网络环境而异，建议在稳定的网络环境下操作。

## 快速开始

Qwen3-32B推理需要1台（4卡）Atlas 800T/800I A2（64G）服务器服务器（基于BF16权重）。昇思MindSpore提供了Qwen3-32B推理可用的Docker容器镜像，供开发者快速体验。

### 停止其他进程，避免服务器中其他进程影响

```bash
pkill -9 python
pkill -9 mindie
pkill -9 ray
```

### 下载昇思 MindSpore 推理容器镜像

执行以下 Shell 命令，拉取昇思 MindSpore Qwen3 推理容器镜像：

```bash
docker pull swr.cn-central-221.ovaijisuan.com/mindformers/qwen3_mindspore2.6.0-infer:20250428
```

### 启动容器

执行以下命令创建并启动容器（/home/work/Qwen3-32B用于存放权重路径）：

```bash
docker run -it --privileged  --name=Qwen3_32B --net=host \
   --shm-size 500g \
   --device=/dev/davinci0 \
   --device=/dev/davinci1 \
   --device=/dev/davinci2 \
   --device=/dev/davinci3 \
   --device=/dev/davinci4 \
   --device=/dev/davinci5 \
   --device=/dev/davinci6 \
   --device=/dev/davinci7 \
   --device=/dev/davinci_manager \
   --device=/dev/hisi_hdc \
   --device /dev/devmm_svm \
   -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
   -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
   -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
   -v /usr/local/sbin:/usr/local/sbin \
   -v /etc/hccn.conf:/etc/hccn.conf \
   -v /home:/home \
   swr.cn-central-221.ovaijisuan.com/mindformers/qwen3_mindspore2.6.0-infer:20250428
   /bin/bash
```

#### 注意事项：

- 如果部署在多机上，每台机器中容器的hostname不能重复。如果有部分宿主机的hostname是一致的，需要在起容器的时候修改容器的hostname。
- 后续所有操作均在容器内操作。

## 服务化部署

### 1. 添加环境变量

在服务器中添加如下环境变量：

```bash
export MINDFORMERS_MODEL_CONFIG=/usr/local/Python-3.11/lib/python3.11/site-packages/research/qwen3/qwen3_32b/predict_qwen3_32b_instruct.yaml
export ASCEND_CUSTOM_PATH=$ASCEND_HOME_PATH/../
export vLLM_MODEL_BACKEND=MindFormers
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

### 3. 拉起服务

执行以下命令拉起服务：

```bash
python3 -m vllm_mindspore.entrypoints vllm.entrypoints.openai.api_server --model "/home/work/Qwen3-32B" --trust_remote_code --tensor_parallel_size=4 --max-num-seqs=192 --max_model_len=32768 --max-num-batched-tokens=16384 --block-size=32 --gpu-memory-utilization=0.9
```

### 4. 执行推理请求测试

打开新的窗口，执行以下命令发送推理请求测试，qwen3提供开启思考模式，如下分别是两种方式的命令。

开启思考模式

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "/home/work/Qwen3-32B",
  "messages": [
    {"role": "user", "content": "你是Qwen2.5还是Qwen3？"}
  ],
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0,
  "max_tokens": 4096,
  "presence_penalty": 1.05,
  "chat_template_kwargs": {"enable_thinking": true}
}'
```

关闭思考模式

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "/home/work/Qwen3-32B",
  "messages": [
    {"role": "user", "content": "你是Qwen2.5还是Qwen3？"}
  ],
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0,
  "max_tokens": 4096,
  "presence_penalty": 1.05,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## 声明

本文档提供的模型代码、权重文件和部署镜像，当前仅限于基于昇思MindSpore AI框架体验Qwen3-32B的部署效果，不支持生产环境部署。相关使用问题请反馈至[Issue](https://gitee.com/mindspore/mindformers/issues/new)。