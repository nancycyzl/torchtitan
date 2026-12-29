# 03 模型抽象层：`BaseModel`、`Decoder`、Attention/RoPE 与 Llama 3 精读

> **定位**：理解现代训练框架的“模型代码”和普通 PyTorch 教程里的 `nn.Module` 有什么本质区别——**模块化复用**、**边界 SPMD 声明**、**权重初始化解耦**、以及**与 Hugging Face 权重格式的双向映射**。

---

## 1. 学习目标

- 理解 TorchTitan 的三层模型结构：`models/base/`（基类契约）→ `models/common/`（可复用积木）→ `models/llama3/`（具体模型组装与规格定义）。
- 读懂 `BaseModel` / `BaseModule` 提供的统一能力：参数初始化（`init_states`）、`ShardingConfig` 声明、边界检查（`forward_with_boundary_checks`）和 Pipeline 切分友好结构。
- 彻底吃透 Llama 3 的完整前向链路：`VocabParallelEmbedding` → `TransformerBlock`（`RMSNorm` + `GQAttention` + `RoPE` + `FeedForward/SwiGLU`）→ `RMSNorm` → `LM Head`。
- 理解 `StateDictAdapter` 如何把 TorchTitan 内部权重名无缝转换成 Hugging Face `safetensors` 格式（反之亦然）。

---

## 2. 架构与数据流图

```mermaid
flowchart TB
    IN["input_ids: (T,) 或 (B, S)\n+ positions + AttentionMetadata"]
    EMB["VocabParallelEmbedding\n(models/common/embedding.py)"]
    subgraph LAYER["TransformerBlock × N (models/llama3/model.py)"]
        N1["RMSNorm"]
        ATTN["GQAttention\nQKV Linear → RoPE → InnerAttention (Varlen/Flex)\n→ Output Linear"]
        R1["Residual Add"]
        N2["RMSNorm"]
        FFN["FeedForward (SwiGLU)\nw1, w3 → SiLU(w1)*w3 → w2"]
        R2["Residual Add"]
        N1 --> ATTN --> R1 --> N2 --> FFN --> R2
    end
    NORM["Final RMSNorm"]
    HEAD["LM Head Linear\n(配合 ChunkedLoss 计算词表交叉熵)"]

    IN --> EMB --> LAYER --> NORM --> HEAD
```

---

## 3. 核心源码精读路径（按顺序读）

1. **[torchtitan/models/README.md](../torchtitan/models/README.md)** — 官方“如何给 TorchTitan 添加一个新模型”指南，直接揭示模型层的设计规范。
2. **基类契约层**：
   - [torchtitan/models/base/model.py](../torchtitan/models/base/model.py) — `BaseModel` 的统一接口（`init_states`、`verify_module_protocol` 等）。
   - [torchtitan/models/base/module.py](../torchtitan/models/base/module.py) — `BaseModule`、`forward_with_boundary_checks`（看清模型前向如何在边界做 SPMD 校验）。
   - [torchtitan/models/base/sharding.py](../torchtitan/models/base/sharding.py) — `ShardingConfig` 如何附着在每个子模块 Config 上。
   - [torchtitan/models/base/state_dict_adapter.py](../torchtitan/models/base/state_dict_adapter.py) — Hugging Face 权重适配基类。
3. **公共积木层**：
   - [torchtitan/models/common/decoder.py](../torchtitan/models/common/decoder.py) & [torchtitan/models/common/decoder_sharding.py](../torchtitan/models/common/decoder_sharding.py) — 通用 Decoder 骨架（为什么 Llama/Qwen/DeepSeek 都能复用同一套 Decoder 编排与并行切分规则？）。
   - [torchtitan/models/common/attention/attention.py](../torchtitan/models/common/attention/attention.py) — `GQAttention` 与 `VarlenInnerAttention` / `FlexInnerAttention`（重点看清为什么去掉了传统 `sdpa`，统一基于 `positions` 做变长打包注意力）。
   - [torchtitan/models/common/rope.py](../torchtitan/models/common/rope.py) — RoPE 实现（注意看它如何区分 eager 复数路径 vs `torch.compile` 实数融合路径！）。
   - [torchtitan/models/common/feed_forward.py](../torchtitan/models/common/feed_forward.py) & [torchtitan/models/common/param_init.py](../torchtitan/models/common/param_init.py) — SwiGLU 与参数初始化规范。
4. **Llama 3 具体实现**：
   - [torchtitan/models/llama3/model.py](../torchtitan/models/llama3/model.py)
   - [torchtitan/models/llama3/flavors.py](../torchtitan/models/llama3/flavors.py)（看 `debugmodel` / `8B` / `70B` / `405B` 如何用配置表组装出来）
   - [torchtitan/models/llama3/state_dict_adapter.py](../torchtitan/models/llama3/state_dict_adapter.py)

---

## 4. Colab 单卡动手实验

### 实验 3.1：在 Meta Device 上构建 Llama 3 8B（0 显存！）并打印结构与参数量
感受一下“不占 GPU 显存也能完整检查 8B 模型结构与分片声明”：

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
python - << 'EOF'
import torch
from torchtitan.models.llama3 import build_model_config

cfg = build_model_config("8B", seq_len=4096)
with torch.device("meta"):
    model = cfg.build()

total_params = sum(p.numel() for p in model.parameters())
print(f"Llama 3 8B total params: {total_params:,} ({total_params/1e9:.2f}B)")
print("\nTop-level modules:")
for name, mod in model.named_children():
    print(f"  {name}: {type(mod).__name__}")
print("\nLayer 0 structure:")
print(model.layers["0"])
EOF
```

### 实验 3.2：对比 `debugmodel` 的 `state_dict` 与 HF 格式转换
```bash
python - << 'EOF'
import torch
from torchtitan.models.llama3 import build_model_config

cfg = build_model_config("debugmodel", seq_len=512)
model = cfg.build()
model.init_states()
sd = model.state_dict()
print(f"TorchTitan state_dict keys ({len(sd)} total), first 10:")
for k in list(sd.keys())[:10]:
    print(" ", k, tuple(sd[k].shape))
EOF
```

---

## 5. 验收思考题

1. 为什么 TorchTitan 要把参数初始化逻辑写成 `param_init` 字典并在 `init_states()` 中统一执行，而不是直接写在每个模块的 `__init__()` 里？
2. 什么是 **varlen（变长打包）Attention**？相比传统的 `(B, S)` 零填充（padding）Attention，它在计算效率和显存上有什么优势？
3. 在 [torchtitan/models/common/rope.py](../torchtitan/models/common/rope.py) 里，为什么 `torch.compiler.is_compiling()` 为 True 和 False 时走了两套不同的 RoPE 计算逻辑？
4. 为什么 `StateDictAdapter` 对开源大模型训练框架极其重要？如果模型用了 QKV 融合线性层（`qkv_linear`），在导出给 Hugging Face 时 `StateDictAdapter` 需要做什么转换？

---

## 6. 个人笔记区

> （记录你对 Llama 3 各层张量 shape 变化与 `ShardingConfig` 的理解）
