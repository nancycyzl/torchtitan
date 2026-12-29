# 06 N-D 并行组合：TP（Async TP）、PP（1F1B / Interleaved）与 CP

> **定位**：当模型扩展到 70B / 405B 且上下文拉长到 32K / 128K 时，单靠 FSDP2 不足以在显存与通信效率之间取得最优解。本章吃透另外三种核心并行维度：**TP（张量并行）**、**PP（流水线并行）**、**CP（上下文并行）**，以及它们如何与 FSDP2 组成 4D 并行。

---

## 1. 学习目标

- **Tensor Parallel（TP）+ Sequence Parallel（SP）+ Loss Parallel**：
  - 掌握 Megatron 风格 `ColwiseParallel`（按列切）+ `RowwiseParallel`（按行切）如何把每层 Attention / MLP 压缩到仅需 1 次通信；
  - 理解 Sequence Parallel 如何切分 RMSNorm / Residual 激活，以及 **Async TP**（基于 Symmetric Memory）如何把矩阵乘法和通信细粒度重叠。
- **Pipeline Parallel（PP）**：
  - 理解把模型按层切分到多个 Stage（`model_parts`）后，**GPipe / 1F1B / Interleaved 1F1B / ZeroBubble** 调度器如何压低流水线气泡（Bubble Ratio）；
  - 理解为什么 PP 会引入 `model_parts: list[nn.Module]`（虚拟 Stage）。
- **Context Parallel（CP）**：
  - 理解长序列场景下激活显存按 $O(S)$ 甚至 $O(S^2)$ 暴涨的问题；
  - 理解 TorchTitan 支持的两种 CP 机制：**All-Gather KV** 与 **Ulysses（All-to-All 换 Head 维度）**。

---

## 2. 4D 并行切分维度总览

```mermaid
flowchart TB
    W["4D 并行世界网格\nWorld Size = PP × DP(FSDP) × CP × TP"]
    W --> PP["Pipeline Parallel (PP)\n切分：模型层数 (Layers)\n通信：Stage 间 P2P Send/Recv\n放置：跨机 (IB/RoCE)"]
    W --> DP["Data Parallel / FSDP2 (DP)\n切分：Batch + 参数/梯度/优化器\n通信：AllGather + ReduceScatter\n放置：跨机/机内皆可"]
    W --> CP["Context Parallel (CP)\n切分：序列长度 (SeqLen)\n通信：KV AllGather 或 Ulysses AllToAll\n放置：高带宽域"]
    W --> TP["Tensor Parallel (TP)\n切分：单层隐藏维 / Head / Vocab\n通信：每层 AllGather + ReduceScatter\n放置：必须机内 NVLink！"]
```

| 并行维度 | 主要缓解的瓶颈 | 通信频次与带宽要求 | 对计算效率的典型影响 |
| --- | --- | --- | --- |
| **FSDP2** | 静态显存（权重/优化器） | 每层前向/反向各一次，易与计算重叠 | 通用主力 |
| **TP + SP** | 单层权重与激活过大 | 极高（每层 2~4 次），**强依赖机内 NVLink** | 切得太细会导致小矩阵计算不饱和 |
| **PP** | 跨机大模型参数与通信墙 | 仅 Stage 边界传激活/梯度，通信量最小 | 存在 Pipeline Bubble，需足够多 microbatch |
| **CP** | 超长上下文（32K~1M）激活 OOM | 每层 Attention 交换 KV 或 QKV | 序列足够长时收益显著 |

---

## 3. 核心源码精读路径（按顺序读）

1. **Tensor Parallel 与 Async TP**：
   - 回看 [torchtitan/models/common/decoder_sharding.py](../torchtitan/models/common/decoder_sharding.py) — 看清 `qkv_linear`、`o_proj`、`w1/w3`、`w2`、`tok_embeddings`、`lm_head` 在 `tp` 轴上的 `S(0)` / `S(1)` / `R` 布局。
   - [torchtitan/config/transform/async_tensor_parallel.py](../torchtitan/config/transform/async_tensor_parallel.py) — 看看如何通过 Transform 一键开启 Async TP。
   - [docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md](../docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md) — 看看 Async TP 在 H100 上的实测收益。
2. **Pipeline Parallel**：
   - [torchtitan/distributed/PIPELINE_PARALLEL.md](../torchtitan/distributed/PIPELINE_PARALLEL.md) — 官方 PP 文档必读（清楚解释了 Stage 划分、调度策略与虚拟 Stage）。
   - [torchtitan/distributed/pipeline_parallel.py](../torchtitan/distributed/pipeline_parallel.py) — 精读 `pipeline_module` 如何按层裁剪模型，只保留当前 PP rank 负责的 `layers`、`tok_embeddings`（仅第一 stage）和 `norm`/`lm_head`（仅最后 stage）。
   - 回看 [torchtitan/training_engine.py](../torchtitan/training_engine.py) 中 `has_pp` 分支 — 看 `pp_schedule.step()` 如何驱动 microbatch 调度。
3. **Context Parallel**：
   - [torchtitan/distributed/context_parallel.py](../torchtitan/distributed/context_parallel.py) & [torchtitan/config/transform/context_parallel.py](../torchtitan/config/transform/context_parallel.py) — 看看 CP 如何切分序列输入并在 Attention 内触发通信。
4. **生产级组合案例**：
   - [torchtitan_recipes/models/llama3.py](../torchtitan_recipes/models/llama3.py) — 对照 `llama3_8b` 和 `llama3_70b` 的 `ParallelismConfig`，体会真实 8B vs 70B 的并行度配比。

---

## 4. Colab 单卡动手实验

### 实验 6.1：在单卡上模拟 16 卡 4D 并行（`PP=2, DP=2, CP=2, TP=2`），分别扮演 PP Rank 0 和 PP Rank 1！
这是理解 PP Stage 切分与 N-D Mesh 最震撼的实验：

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
cat << 'EOF' > /tmp/ch06_4d_fake.py
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

def llama3_4d_16gpu():
    p = ParallelismConfig(
        pipeline_parallel_degree=2,
        pipeline_parallel_schedule="1F1B",
        data_parallel_shard_degree=2,
        context_parallel_degree=2,
        tensor_parallel_degree=2,
    )
    cfg = llama3_debugmodel(parallelism=p, attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    cfg.training.local_batch_size = 8
    return cfg
EOF

# 扮演 PP Stage 0（逻辑 Rank 0）
PYTHONPATH=/tmp NGPU=16 FAKE_PP_RANK=0 COMM_BACKEND=fake MODULE=ch06_4d_fake CONFIG=llama3_4d_16gpu ./run_train.sh

# 扮演 PP Stage 1（逻辑 Rank 8）
PYTHONPATH=/tmp NGPU=16 FAKE_PP_RANK=1 COMM_BACKEND=fake MODULE=ch06_4d_fake CONFIG=llama3_4d_16gpu ./run_train.sh
```

**观察重点**：
- 对比 `FAKE_PP_RANK=0` 与 `FAKE_PP_RANK=1` 日志中各自拥有的模型参数量、包含的层编号（例如 Stage 0 是否有 `tok_embeddings`、Stage 1 是否有 `lm_head`）以及 Mesh 维度！

---

## 5. 验收思考题

1. 为什么在标准 Transformer Block 中，MLP 的第一层（`w1/w3`）采用列切分（Colwise），第二层（`w2`）采用行切分（Rowwise）？如果反过来切，通信次数会发生什么变化？
2. 为什么 **Tensor Parallel** 几乎从不跨节点（通常 TP ≤ 8），而 **Pipeline Parallel** 适合放在跨节点维度？
3. **1F1B** 和 **Interleaved 1F1B** 分别解决什么问题？后者引入虚拟 Stage（每张卡持有多个不连续的层块）是如何缩小气泡比例的，又增加了什么通信开销？
4. Context Parallel（CP）下，为什么直接把一个长序列切成两半送进因果自注意力（Causal Attention）会导致负载不均衡？通常怎么解决（如 Zig-Zag / Round-Robin 切分）？

---

## 6. 个人笔记区

> （记录 `FAKE_PP_RANK=0` vs `1` 的模型层分布与参数量对比）
