# vLLM-MindSpore

## 概述
vLLM-MindSpore 是一个基于 MindSpore 的高效大语言模型推理框架。它结合了 vLLM 的高效推理能力和 MindSpore 的深度学习框架优势，支持多种大语言模型的快速部署和推理。

## 安装

### 从源码安装
```bash
git clone https://gitee.com/your-repo/vllm-mindspore.git
cd vllm-mindspore
pip install -e .
```

### 使用 Docker 安装
#### 预构建镜像
```bash
docker pull your-dockerhub/vllm-mindspore:latest
```

#### 从源码构建镜像
```bash
docker build -t your-dockerhub/vllm-mindspore:latest .
```

## 推理与服务部署

### 离线推理
以下是一个简单的离线推理示例：

```python
from vllm_mindspore import LLM, SamplingParams

# 示例提示
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# 创建采样参数对象
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# 创建 LLM
llm = LLM(model="path/to/model")

# 从提示生成文本
outputs = llm.generate(prompts, sampling_params)

# 打印输出
for output in outputs:
    print(output)
```

### 服务化部署（兼容 OpenAI API）

你可以将模型部署为一个兼容 OpenAI API 的服务：

```bash
python -m vllm_mindspore.entrypoints.openai.api_server --model path/to/model --host 0.0.0.0 --port 8000
```

然后通过 HTTP 请求进行推理：

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "path/to/model",
        "prompt": "Hello, my name is",
        "max_tokens": 50
    }'
```

## 贡献

欢迎贡献代码和文档！请参考 [CONTRIBUTING.md](CONTRIBUTING.md) 获取更多信息。

## 许可证

本项目采用 Apache-2.0 许可证。详情请参阅 [LICENSE](LICENSE) 文件。