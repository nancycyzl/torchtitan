# 05 分布式基石：`ParallelismContext`、`spmd_types` 与 FSDP2

> **定位**：正式进入大模型训练框架最核心的深水区。这一章先打通 TorchTitan 分布式系统的**两大底座**（`ParallelismContext` + `spmd_types`）和**最基础也是最重要的数据并行方案 FSDP2**。

---

## 1. 学习目标

- 彻底理解 `ParallelismContext` 如何根据 `ParallelismConfig` 构建多维 `DeviceMesh`（`pp`、`dp_replicate`、`dp_shard`、`cp`、`tp`、`ep`）及派生扁平 Mesh（如 `dp_shard_cp`、`dp_cp`、`loss_parallel`）。
- 理解 TorchTitan 的独特架构亮点——**`spmd_types`（声明式 SPMD 类型系统）**：为什么大模型并行代码最容易写出隐蔽的 sharding bug，以及如何用类型标注 + 边界检查把并行意图显式化。
- 彻底搞懂 **FSDP2（`fully_shard`）** 的工作原理：
  - 基于 `DTensor` 的 per-parameter 分片（相比 FSDP1 的 `FlatParameter` 有什么革命性简化？）；
  - 前向 `AllGather` → 计算 → 释放非分片权重 → 反向 `AllGather` → 计算梯度 → `ReduceScatter` → 释放的完整生命周期；
  - **HSDP（Hybrid Sharded Data Parallel）**：节点内 `dp_shard` 分片 + 节点间 `dp_replicate` 副本。
- 了解 `storage_sharding/` 抽象层（`fsdp.py` 与 `flex_shard.py`）。

---

## 2. 架构与生命周期图

### 2.1 FSDP2 单层前向与反向生命周期
```mermaid
sequenceDiagram
    participant L0 as Layer i (Sharded DTensor)
    participant COMM as NCCL Stream (dp_shard)
    participant COMP as Compute Stream

    Note over L0,COMP: Forward
    COMM->>L0: AllGather(Layer i params) [可与 Layer i-1 计算重叠]
    COMP->>L0: Forward(x, unsharded_params)
    L0->>L0: reshard(): 释放完整权重，仅保留本卡分片

    Note over L0,COMP: Backward
    COMM->>L0: AllGather(Layer i params) [可与 Layer i+1 反向重叠]
    COMP->>L0: Backward -> 计算 dW (完整梯度)
    L0->>L0: reshard(): 释放完整权重
    COMM->>L0: ReduceScatter(dW) -> 本卡仅保留对应分片的梯度
```

### 2.2 声明式 `ShardingConfig` 与 `spmd_types`
在 TorchTitan 里，模型模块自己声明**输入、参数、输出在各 Mesh 轴上的期望分布**（例如 `R`=Replicate, `S(0)`=Shard(0), `V`=Varying/按数据切分），在模块边界由 `forward_with_boundary_checks` 自动检查或触发重分布。这让“模型定义”与“并行组合”彻底解耦！

---

## 3. 核心源码精读路径（按顺序读）

1. **Mesh 与并行上下文**：
   - [torchtitan/distributed/PARALLELISM_CONTEXT.md](../torchtitan/distributed/PARALLELISM_CONTEXT.md) — 必读！把所有 Mesh 轴的顺序和组合规则讲得非常清楚。
   - [torchtitan/distributed/parallelism_context.py](../torchtitan/distributed/parallelism_context.py) — 精读 `ParallelismContext` 如何构建世界网格、切片子网格和 fake/real 进程组。
2. **SPMD 类型系统**：
   - [torchtitan/distributed/spmd_types.py](../torchtitan/distributed/spmd_types.py) — 看清 `SpmdType` 与 `DTensor` placements 的对应关系。
   - 回看 [torchtitan/models/common/decoder_sharding.py](../torchtitan/models/common/decoder_sharding.py) — 看一个真实模型（Llama 3）的 `ShardingConfig` 是怎么写出来的。
3. **FSDP2 实现与存储分片协议**：
   - [torchtitan/distributed/FSDP.md](../torchtitan/distributed/FSDP.md) — 官方 FSDP2 架构文档必读。
   - [torchtitan/distributed/fsdp.py](../torchtitan/distributed/fsdp.py) & [torchtitan/distributed/fsdp_lifecycle.py](../torchtitan/distributed/fsdp_lifecycle.py) — 精读混合精度配置（`MixedPrecisionPolicy`）、`reshard_after_forward`、手动 prefetch 与生命周期钩子。
   - [torchtitan/distributed/storage_sharding/protocol.py](../torchtitan/distributed/storage_sharding/protocol.py) & [torchtitan/distributed/storage_sharding/fsdp.py](../torchtitan/distributed/storage_sharding/fsdp.py) — 看清存储分片如何被抽象成统一协议。

---

## 4. Colab 单卡动手实验

### 实验 5.1：用 `COMM_BACKEND=fake` 在单卡上模拟 8 卡 FSDP2（与 HSDP 2×4）
感受 TorchTitan 最强学习利器：用 1 张 GPU 构造 8 卡逻辑拓扑，检查 FSDP2 分片后的真实参数 shape 与显存变化！

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
cat << 'EOF' > /tmp/ch05_fsdp_fake.py
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

def fsdp8():
    p = ParallelismConfig(data_parallel_shard_degree=8)
    cfg = llama3_debugmodel(parallelism=p, attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    return cfg

def hsdp_2x4():
    p = ParallelismConfig(data_parallel_replicate_degree=2, data_parallel_shard_degree=4)
    cfg = llama3_debugmodel(parallelism=p, attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    return cfg
EOF

# 1. 模拟 8 卡 FSDP2（单步快速验证）
PYTHONPATH=/tmp NGPU=8 COMM_BACKEND=fake MODULE=ch05_fsdp_fake CONFIG=fsdp8 ./run_train.sh

# 2. 模拟 2×4 HSDP
PYTHONPATH=/tmp NGPU=8 COMM_BACKEND=fake MODULE=ch05_fsdp_fake CONFIG=hsdp_2x4 ./run_train.sh
```

**观察重点**：
- 查看日志里的 `Building device mesh with parallelism: ...` 和 `CUDA memory usage for model`；
- 对比 `NGPU=1` vs `NGPU=8 (dp_shard=8)` 下，模型静态显存是否近似按 1/8 缩小！

---

## 5. 验收思考题

1. 相比 FSDP1（把一整层参数拍扁成一个巨大的 1D `FlatParameter`），FSDP2 改为基于 `DTensor` 按单个参数（per-parameter）沿第 0 维切分，这给 Checkpoint、Tensor Parallel 组合以及自定义优化器带来了什么好处？
2. 什么时候应该打开 `reshard_after_forward=True`（ZeRO-3），什么时候设成 `False`（类似 ZeRO-2）？两者的显存与通信量如何权衡？
3. HSDP（`dp_replicate > 1` 且 `dp_shard > 1`）为什么在多机训练中非常重要？哪一维放机内 NVLink，哪一维放机间 InfiniBand/RoCE？
4. 在 `ParallelismContext` 里，为什么要把 `dp_shard` 和 `cp` 合并成一个 `dp_shard_cp` 网格给 FSDP2 使用？

---

## 6. 个人笔记区

> （记录实验 5.1 中 1 卡 vs 8 卡的 Mesh 输出与显存数据对比）
