# 09 进阶实战：MoE 架构、Expert Parallel（DeepEP / Dist-MoE）与 DeepSeek V3 精读

> **定位**：当代前沿大模型（DeepSeek V3/V4、Qwen3/4 MoE、Kimi K3、Muse Spark）几乎全面转向 **稀疏混合专家（MoE）+ 新型注意力（如 MLA）**。这一章以 **DeepSeek V3** 为载体，把你在前面学到的所有并行与优化知识升级到 MoE 时代。

---

## 1. 学习目标

- 理解 **DeepSeek V3** 相比 Llama 3 的三大核心架构革新：
  1. **MLA（Multi-head Latent Attention）**：低秩压缩 KV Cache 的数学直觉与实现细节；
  2. **Fine-grained MoE + Shared Experts + Auxiliary-Loss-Free 负载均衡**：Router Top-K 选路、无辅助损失的 bias 负载均衡策略；
  3. **MTP（Multi-Token Prediction）**：多 Token 预测模块如何挂接在 Decoder 后面参与训练。
- 彻底搞懂 **Expert Parallel（EP）** 的通信本质：
  - **Token Dispatch（All-to-All）** → 各卡本地对分配到的 Token 做 **Grouped GEMM（分组矩阵乘）** → **Token Combine（All-to-All）**；
  - 了解 `AllToAllTokenDispatcher`、`DeepEP` / `HybridEP` 以及面向 Blackwell 的 **Dist-MoE**（将 Dispatch + Expert Compute + Combine 融合）。
- 理解 MoE 模型下的 **5D 并行组合**（`PP × DP × CP × TP × EP`，以及 `ETP`：Expert Tensor Parallel）。

---

## 2. MoE + Expert Parallel 数据流图

```mermaid
flowchart LR
    X["输入 Tokens\n(各卡持有一部分序列)"] --> GATE["Router / Gate\n计算每个 Token 的 Top-K 专家权重"]
    GATE --> DISP["Token Dispatch\nAll-to-All 通信\n(AllToAll / DeepEP / HybridEP)"]
    DISP --> EXP["本地 Experts 计算\nGrouped GEMM (W1, W3, W2)\n+ Shared Experts (本地并行算)"]
    EXP --> COMB["Token Combine\nAll-to-All 通信\n按路由权重加权还原回原卡"]
    COMB --> OUT["输出 Tokens\n(回到原卡原位置)"]
```

---

## 3. 核心源码精读路径（按顺序读）

1. **通用 MoE 基础设施**：
   - [torchtitan/models/common/moe/](../torchtitan/models/common/moe/) — 浏览目录下的 `moe.py`、`router.py`、`token_dispatcher.py`、`grouped_mm.py`（重点看 Router、Token 排列/反排列、Grouped GEMM 以及不同 TokenDispatcher 实现）。
   - [torchtitan/models/common/dist_moe/README.md](../torchtitan/models/common/dist_moe/README.md) — 了解 Dist-MoE 如何打破“Dispatch → GEMM → Combine”串行墙。
   - [torchtitan/distributed/deepep/](../torchtitan/distributed/deepep/) — 浏览 DeepEP 通信封装。
2. **DeepSeek V3 源码精读**：
   - [torchtitan/models/deepseek_v3/README.md](../torchtitan/models/deepseek_v3/README.md) — DeepSeek V3 官方指南。
   - [torchtitan/models/deepseek_v3/attention.py](../torchtitan/models/deepseek_v3/attention.py) — 精读 **MLA** 实现（对比第 03 章的 `GQAttention`，重点看 `q_a_proj/q_b_proj`、`kv_a_proj_with_mqa/kv_b_proj` 以及 Decoupled RoPE！）。
   - [torchtitan/models/deepseek_v3/model.py](../torchtitan/models/deepseek_v3/model.py) & [torchtitan/models/deepseek_v3/moe.py](../torchtitan/models/deepseek_v3/moe.py) — 看 Dense 前几层 + 后续 MoE 层的混合组装。
   - [torchtitan/models/deepseek_v3/MTP.md](../torchtitan/models/deepseek_v3/MTP.md) & [torchtitan/models/deepseek_v3/mtp.py](../torchtitan/models/deepseek_v3/mtp.py) — 理解 Multi-Token Prediction 的结构与 Loss 权重。
   - [torchtitan/models/deepseek_v3/sharding.py](../torchtitan/models/deepseek_v3/sharding.py) — 重点看 **Attention 与 MoE 的不同并行切分策略**（为什么 Attention 可以走 DP/CP/TP，而 MoE Experts 走 EP/ETP？）。
3. **生产级 671B Recipe 对照**：
   - [torchtitan_recipes/models/deepseek_v3.py](../torchtitan_recipes/models/deepseek_v3.py) — 看看 671B 参数模型如何配置并行度、MXFP8/NVFP4 量化与 TokenDispatcher。

---

## 4. Colab 单卡动手实验

### 实验 9.1：对比 DeepSeek V3 671B 的总参数量 vs 激活参数量（Meta Device，0 显存）
```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
python - << 'EOF'
import torch
from torchtitan.models.deepseek_v3 import build_model_config

cfg = build_model_config("debugmodel", seq_len=512)
with torch.device("meta"):
    m = cfg.build()
print("DeepSeek V3 debugmodel layers:", len(m.layers))
print("Layer 0 (Dense):", type(m.layers["0"].feed_forward).__name__)
print("Layer 1 (MoE):  ", type(m.layers["1"].moe).__name__ if hasattr(m.layers["1"], "moe") else type(m.layers["1"]).__name__)
EOF
```

### 实验 9.2：用 `COMM_BACKEND=fake` 在单卡上模拟 8 卡 Expert Parallel（`EP=4, DP_SHARD=2`）
```bash
cat << 'EOF' > /tmp/ch09_dsv3_ep.py
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel

def dsv3_ep4_dp2():
    p = ParallelismConfig(
        data_parallel_shard_degree=2,
        expert_parallel_degree=4,
    )
    cfg = deepseek_v3_debugmodel(parallelism=p, attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    return cfg
EOF

PYTHONPATH=/tmp NGPU=8 COMM_BACKEND=fake MODULE=ch09_dsv3_ep CONFIG=dsv3_ep4_dp2 ./run_train.sh
```

**观察重点**：
- 查看 DeepSeek V3 在 `EP=4` 下每个 Rank 实际持有的 Expert 数量和参数量；
- 在日志中搜索 `active parameters` vs `total parameters`，直观理解稀疏激活比例。

---

## 5. 验收思考题

1. 为什么 MoE 层的计算要使用 **Grouped GEMM** 而不是写一个 Python `for expert in experts:` 循环逐个矩阵乘？
2. 在 Expert Parallel 中，如果路由严重不均衡（比如 80% 的 Token 都涌向了 0 号专家），会对多卡训练吞吐和显存造成什么灾难性后果？DeepSeek V3 的 **Auxiliary-Loss-Free** 负载均衡是怎么缓解这个问题的？
3. DeepSeek V3 的 **MLA** 为什么能把推理时的 KV Cache 压缩一个数量级？在训练阶段，MLA 又是如何与 Decoupled RoPE 配合的？
4. 为什么在 671B DeepSeek V3 这种超大规模 MoE 训练中，很多时候会看到 `EP` 开得很大（比如 32/64），而 `ETP`（Expert Tensor Parallel）设为 1？

---

## 6. 个人笔记区

> （记录你对比 Llama 3 与 DeepSeek V3 的架构差异与 EP 模拟实验输出）
