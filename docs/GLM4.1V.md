# GLM4.1V Atlas 300I Duo vLLM+MindSpore 推理指南
- [GLM4.1V Atlas 300I Duo vLLM+MindSpore 推理指南](#GLM4.1V-atlas-300i-duo-vllm-mindspore-推理指南)
  - [下载模型权重](#下载模型权重)
    - [注意事项](#注意事项)
  - [开源镜像一键部署](#开源镜像一键部署)
    - [启动镜像命令](#启动镜像命令)
    - [服务化部署](#服务化部署)
  - [执行推理请求测试](#执行推理请求测试)
  - [附录](#附录)
    - [相关代码仓](#相关代码仓)


## 下载模型权重

参考该文档下载模型权重：https://modelers.cn/models/MindSpore-Lab/GLM-4.1V-9B-Thinking-gs-A8W8

下面以下载到`/home/ckpt/GLM4.1V` 目录为例。

### 注意事项：

* 将 `/home/ckpt/GLM4.1V/config.json` 修改中 `"torch_dtype": "float16",`
* `/home/ckpt/GLM4.1V` 可修改为自定义路径，确保该路径有足够的磁盘空间（约 14GB）。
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
--name GLM4.1V \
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
export ASCEND_RT_VISIBLE_DEVICES=0,1

vllm-mindspore serve "/home/ckpt/GLM4.1V/" --quantization smoothquant --trust_remote_code --tensor_parallel_size=2 --limit_mm_per_prompt='{"video":"0"}' --max-num-seqs=256 --block-size=128 --gpu-memory-utilization=0.8 --max-num-batched-tokens=16384  2>&1 | tee log.txt
``` 
注:由于版本冲突问题，镜像使用不同的conda环境分别部署glm4.1v模型和其他模型，glm4.1v模型 ``boom-glm``，qwen等其他模型 ``boom``。在glm4.1v启动服务之前，请激活conda环境 ``conda activate boom-glm``。

参数含义可参考 [vLLM参数](https://docs.vllm.ai/en/latest/cli/index.html)

## 执行推理请求测试

执行以下命令发起流式推理请求：  
（model项应该设置为和启动服务时的 model 项一致）

```cpp
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/ckpt/GLM4.1V",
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
