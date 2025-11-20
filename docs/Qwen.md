# Qwen系模型 Atlas 300I Duo vLLM+MindSpore 推理指南
- [Qwen系模型 Atlas 300I Duo vLLM+MindSpore 推理指南](#Qwen系模型-atlas-300i-duo-vllmmindspore-推理指南)
  - [下载模型权重](#下载模型权重)
    - [注意事项](#注意事项)
  - [开源镜像部署](#开源镜像部署)
    - [启动镜像命令](#启动镜像命令)
    - [服务化部署](#服务化部署)
    - [Mutilora功能](#服务化部署)
  - [执行推理请求测试](#执行推理请求测试)
  - [附录](#附录)
    - [相关代码仓](#相关代码仓)


## 下载模型权重

目前boom版本支持qwen2/3系列qwen3-moe-30B模型部署，以qwen3-moe-30B模型为例，可以从 [https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) 上下载模型权重。

下面以下载到`/home/ckpt/Qwen3-moe` 目录为例。

### 注意事项：

* 将 `/home/ckpt/Qwen3-moe/config.json` 修改中 `"torch_dtype": "float16",`
* `/home/ckpt/Qwen3-moe` 可修改为自定义路径，确保该路径有足够的磁盘空间（约 57GB）。
* 下载时间可能因网络环境而异，建议在稳定的网络环境下操作。


## 开源镜像部署

可使用以下命令拉取镜像。

```shell
# aarch64
docker pull hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.2.0-aarch64-300I-Duo-openeuler24.03-lts-sp2

# x86_64
docker pull hub.oepkgs.net/oedeploy/openeuler/x86_64/intelligence_boom:0.2.0-x86_64-300I-Duo-openeuler24.03-lts-sp2
```

### 启动镜像命令

假设您的NPU设备安装在/dev/davinci[0-3]上，并且您的NPU驱动程序安装在/usr/local/Ascend上(以aarch64为例)：

```shell
docker run
--name qwen3-moe \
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
-v /home:/home \
-it hub.oepkgs.net/oedeploy/openeuler/aarch64/intelligence_boom:0.2.0-aarch64-300I-Duo-openeuler24.03-lts-sp2 \
/bin/bash
```

### 服务化部署

使用如下脚本直接部署：

```shell
export VLLM_MS_MODEL_BACKEND=Native
export MS_ALLOC_CONF=enable_vmm:true
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

vllm-mindspore serve "/home/ckpt/Qwen3-moe/" --trust_remote_code --tensor_parallel_size=4 --max-num-seqs=256 --block-size=128 --gpu-memory-utilization=0.5 --max-num-batched-tokens=4096 --max-model-len=8192 2>&1 | tee log.txt
```
注:由于版本冲突问题，镜像使用不同的conda环境分别部署glm4.1v模型和其他模型，glm4.1v模型 ``boom-glm``，qwen等其他模型 ``boom``。在qwen模型启动服务之前，请激活conda环境 ``conda activate boom``。

参数含义可参考 [vLLM参数](https://docs.vllm.ai/en/latest/cli/index.html)

### Mutilora功能

目前仅Qwen2/2.5模型支持mutilora功能，可使用如下脚本直接部署：

```shell
export VLLM_MS_MODEL_BACKEND=Native
export MS_ALLOC_CONF=enable_vmm:true
export VLLM_USE_V1=0
export ASCEND_RT_VISIBLE_DEVICES=0,1

vllm-mindspore serve "/home/ckpt/Qwen2.5/" --enable-auto-tool-choice --tool-call-parser hermes --trust_remote_code --tensor_parallel_size=2 --max-num-seqs=64 --block-size=128 --gpu-memory-utilization=0.8 --max-num-batched-tokens=16384 --max-model-len=32768 --enable-lora --lora-modules lora1=/home/ckpt/lora1/ lora1=/home/ckpt/lora1/ --max_lora_rank=32 --max_loras=2 2>&1 | tee log.txt
```

### 注意事项：

* 目前mutilora版本为vllm的v0版本，需要使能VLLM_USE_V1为0。
* 需要修改lora1、lora2为实际lora权重路径，如要使能更多的lora，可在继续添加lora3等（lora1,lora2,lora3仅为lora的name，可以修改为特定的任务名称，如translate等），请确保使用的lora权重是通过基模型训练出来的。
* `max_lora_rank` 需要为32的倍数，至少为32。

## 执行推理请求测试

执行以下命令发起流式推理请求：  
（model项应该设置为和启动服务时的 model 项一致。如果使能了mutilora功能，可将model设置为lora的name进行推理。）

```cpp
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/ckpt/Qwen3-moe",
    "prompt": "Mindspore is",
    "max_tokens": 120,
    "temperature": 0
  }'
```

## 附录
### 相关代码仓
当前代码仓配套如下表所示：
|代码仓|代码仓地址|0.9.1配套分支|
|---|---|---|
|mindspore|[https://gitee.com/mindspore/mindspore.git](https://gitee.com/mindspore/mindspore.git)|r2.7.1|
|vllm|[https://github.com/vllm\-project/vllm.git](https://github.com/vllm-project/vllm.git)|tag:v0.9.1|
|MSAdapter|[https://git.openi.org.cn/OpenI/MSAdapter.git](https://git.openi.org.cn/OpenI/MSAdapter.git)|r0.3.0|
|vllm mindspore|[https://gitee.com/mindspore/vllm\-mindspore.git](https://gitee.com/mindspore/vllm-mindspore.git)|br_infer_boom_1115|
