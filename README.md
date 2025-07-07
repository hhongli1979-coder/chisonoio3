# vLLM-MindSpore

## 概述
vLLM-MindSpore 是一个基于 MindSpore 的高效大语言模型推理框架，专为 Ascend 系列芯片优化。它结合了 vLLM 的高效推理能力和 MindSpore 的分布式训练与推理能力，提供高性能的模型推理服务。

## 前提条件
- 安装 MindSpore（Ascend 版本）
- 安装 Ascend 驱动和相关依赖
- 支持 Ascend 910B 的硬件环境

## 快速开始

### 安装
你可以通过以下方式安装 vLLM-MindSpore：

#### 从源码安装
```bash
git clone https://gitee.com/your-repo/vllm-mindspore.git
cd vllm-mindspore
pip install -e .
```

#### 使用 Docker 镜像
我们提供了预构建的 Docker 镜像，你可以直接使用：
```bash
docker pull your-docker-repo/vllm-mindspore:latest
docker run -it your-docker-repo/vllm-mindspore:latest
```

## 推理与服务部署

### 离线推理
以下是一个简单的离线推理示例：

#### 示例代码
```python
from vllm_mindspore import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# Create an LLM.
llm = LLM(model="Qwen3-0.6B")

# Generate texts from the prompts. The output is a list of RequestOutput objects
# that contain the prompt, generated text, and other information.
outputs = llm.generate(prompts, sampling_params)

# Print the outputs.
for output in outputs:
    print(output)
```

### 服务化部署（OpenAI 兼容接口）
你可以通过以下方式启动一个兼容 OpenAI 接口的服务：
```bash
python -m vllm_mindspore.entrypoints.openai.api_server --model Qwen3-0.6B
```

然后你可以通过 OpenAI 客户端进行调用：
```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "EMPTY"

response = openai.Completion.create(
    model="Qwen3-0.6B",
    prompt="The future of AI is",
    temperature=0.8,
    top_p=0.95,
    max_tokens=100
)
print(response)
```

## 贡献
我们欢迎社区贡献！如果你有任何改进或修复，请提交 Pull Request。请遵循我们的 [贡献指南](.gitee/PULL_REQUEST_TEMPLATE.md)。

## 许可证
本项目采用 Apache-2.0 许可证。详情请参阅 [LICENSE](LICENSE) 文件。