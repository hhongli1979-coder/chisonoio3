# vLLM-MindSpore Beam Search 整合测试套件

## 📋 概述

整合的 Beam Search 功能测试套件，包含所有核心测试功能和KV cache对齐验证，用于验证 vLLM-MindSpore 在 V0 和 V1 架构下的 Beam Search 实现。

## 🏗️ 精简架构

```
test_beam/
├── beam_test.py         # 核心测试逻辑和验证器框架
├── test_v0.py          # V0 架构测试入口
├── test_v1.py          # V1 架构测试入口
├── VALIDATION_GUIDE.md # 验证方法详解
└── README.md           # 本文档
```

## 🚀 快速开始

### 运行 V0 架构测试
```bash
cd test_beam
python test_v0.py
```

### 运行 V1 架构测试
```bash
cd test_beam
python test_v1.py
```

### CI/CD 集成
```bash
# 测试会通过退出码表示结果
python test_v0.py && echo "V0 tests passed" || echo "V0 tests failed"
python test_v1.py && echo "V1 tests passed" || echo "V1 tests failed"
```

## 🧪 整合测试功能

### 1. **基础功能验证**
- Beam count 正确性
- Score ordering 验证（核心指标）
- 文本和token生成完整性
- 数值稳定性（无NaN/Inf）

### 2. **🆕 KV Cache 对齐测试**
- **长度对齐验证**: 检查不同beam的token长度分布合理性
- **缓存一致性**: 验证KV cache在beam search中的正确管理
- **资源释放**: 检查finish_reason的正确设置
- **内存效率**: 监控KV cache的内存使用模式

### 3. **NPU/CPU 分工验证**
- 数据传输一致性检查
- 多次运行结果对比
- 分数计算精度验证
- 排序逻辑正确性

### 4. **参数敏感性测试**
- Temperature 效果验证
- Length penalty 影响分析
- 确定性测试（temperature=0）
- 极端参数稳定性

### 5. **边界情况处理**
- 单beam搜索
- 极短生成（<5 tokens）
- 大beam width（12+）
- 极端length penalty（3.0+）

### 6. **批处理性能**
- 不同批量大小测试
- 吞吐量性能监控
- 资源使用效率
- 并发处理稳定性

### 7. **🆕 PyTorch-MindSpore 兼容性测试**
- **原地操作语义**: masked_fill_、scatter_、add_ 等原地操作的正确性
- **索引与广播**: int64索引、广播操作、gather精度验证
- **排序稳定性**: sort/topk的tie-breaking、稳定性测试
- **数值精度**: softmax/cumsum的数值稳定性验证
- **NPU↔CPU传输**: asnumpy转换的精度保持测试
- **端到端一致性**: 完整Beam Search流程的差异检测

## 🔍 KV Cache 对齐专项验证

### 关键检查项

| 验证项 | 检查内容 | 通过标准 |
|--------|---------|---------|
| **长度对齐** | 不同beam的token长度差异 | 差异 ≤ 30%最大长度 |
| **分布合理性** | token长度分布的离散程度 | 偏差 ≤ 50%平均长度 |
| **Finish状态** | finish_reason的有效性 | 100%非空 |
| **缓存效率** | KV cache管理的资源使用 | 合理范围内 |

### KV Cache 测试场景

```python
# 不同beam width的KV cache对齐
test_cases = [
    {"beam_width": 2, "max_tokens": 30, "name": "Small Beam"},
    {"beam_width": 4, "max_tokens": 50, "name": "Medium Beam"},
    {"beam_width": 8, "max_tokens": 40, "name": "Large Beam"},
]

# 每个场景验证：
# 1. Token长度分布合理性
# 2. Finish reason正确性
# 3. 缓存状态一致性
```

## 📊 综合验证指标

### 数据完整性
- ✅ **Score ordering**: 100% 单调递减
- ✅ **Beam count**: 精确匹配预期数量
- ✅ **数值稳定**: 0 NaN/Inf值

### NPU/CPU一致性
- ✅ **分数一致性**: 误差 < 0.01
- ✅ **排序一致性**: 100% 相同排序
- ✅ **确定性**: temperature=0时100%重现

### KV Cache对齐
- ✅ **长度对齐**: 合理的长度分布
- ✅ **状态管理**: 正确的finish状态
- ✅ **资源效率**: 优化的内存使用

### 🆕 PyTorch-MindSpore兼容性
- ✅ **原地操作**: masked_fill_/scatter_/add_语义一致
- ✅ **索引精度**: int64索引、广播操作正确性
- ✅ **排序稳定**: sort/topk的tie-breaking一致性
- ✅ **数值精度**: softmax/cumsum无underflow/NaN
- ✅ **传输保真**: asnumpy()数据类型和精度保持
- ✅ **端到端**: 完整采样流程零差异

### 性能基准
- ✅ **吞吐量**: 合理的tokens/second
- ✅ **延迟**: 可接受的响应时间
- ✅ **扩展性**: 批处理线性扩展

## 🚨 故障检测能力

整合测试能够检测：

### Beam Search 质量问题
- ⚠️ **分数排序错误** → 立即检测并报告
- ⚠️ **beam选择失误** → 通过多样性验证发现
- ⚠️ **数值不稳定** → NaN/Inf检查捕获

### KV Cache 问题
- ⚠️ **缓存对齐错误** → 长度分布异常检测
- ⚠️ **内存泄漏** → 资源使用监控
- ⚠️ **状态不一致** → finish_reason验证

### NPU/CPU 集成问题
- ⚠️ **数据传输错误** → 一致性检查发现
- ⚠️ **精度损失** → 分数对比检测
- ⚠️ **时序问题** → 性能基准监控

## 🔄 使用建议

### 开发阶段
```bash
# 快速验证修改
python test_v0.py  # 测试V0架构
python test_v1.py  # 测试V1架构
```

### CI/CD 集成
```bash
# 自动化测试管道
set -e  # 遇到错误立即退出
python test_v0.py
python test_v1.py
echo "All beam search tests passed!"
```

### 性能监控
- 定期运行测试收集性能基准
- 监控tokens/second趋势
- 跟踪内存使用模式
- 验证KV cache效率

## 📖 详细文档

- **[VALIDATION_GUIDE.md](VALIDATION_GUIDE.md)**: 详细的验证方法说明
- **beam_test.py**: 完整的测试实现和验证逻辑

---

**整合优势**:
1. **简化使用**: 只需运行2个命令完成全面测试
2. **全面覆盖**: 包含所有关键测试场景和KV cache验证
3. **易于维护**: 单一核心文件包含所有测试逻辑
4. **CI/CD友好**: 清晰的退出码和日志输出