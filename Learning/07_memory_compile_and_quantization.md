# 07 显存与极致性能：Activation Remat、Offload、`local_compile`、CUDA Graph 与低精度量化

> **定位**：把并行框架跑起来只是及格线；真正拉开训练成本和吞吐（MFU）差距的，是**显存换算力（Remat/Offload）**、**编译器算子融合（`local_compile`）**、**CPU Launch 开销消除（CUDA Graph）**以及**新一代硬件低精度（MXFP8 / NVFP4）**。

---

## 1. 学习目标

- 理解 **Activation Remat（激活重计算 / Activation Checkpointing）** 的三档策略：Full、Selective（按算子/比例）、Regional（通过 `torch_remat` 按语义区域精准声明保存 vs 重算）。
- 理解 **Activation Store（激活 CPU Offloading）**：把前向保留的激活异步搬运到主机内存（Pinned CPU RAM），反向前再异步预取回 GPU，实现用 PCIe 带宽换显存。
- 理解 TorchTitan 为什么采用 **Regional `local_compile`**（局部函数级编译）而不是盲目整模型一个大 `torch.compile`，以及它如何与 **Accelerator Graph（CUDA Graph）** 配合消除 Python 调度开销。
- 理解 **MXFP8** 和 **NVFP4** 在训练中的工作机制（前向/反向线性层量化、scaling factor 块大小、尾部敏感层保留 BF16 如 `nvfp4_bf16_tail_fqns`）。

---

## 2. 性能优化协同图

```mermaid
flowchart TB
    STEP["单步训练瓶颈"]
    STEP --> M["显存瓶颈 (OOM)"]
    STEP --> C["算力 / 访存瓶颈 (Memory-bound)"]
    STEP --> L["CPU 发射开销 (CPU-bound)"]

    M --> REMAT["Activation Remat (torch_remat)\n丢弃易重算激活，反向时重算"]
    M --> OFFLOAD["Activation Store Offload\n保留的激活异步卸载到 CPU 内存"]

    C --> COMP["Regional local_compile\n融合 RMSNorm / RoPE / SwiGLU / Loss\n减少 HBM 读写"]
    C --> QUANT["低精度量化 (MXFP8 / NVFP4)\nTensor Core 吞吐翻倍/四倍"]

    L --> CG["Accelerator Graph (CUDA Graph)\n整步前向+反向录制成静态图回放"]
```

---

## 3. 核心源码精读路径（按顺序读）

1. **Activation Remat & Offload**：
   - [torchtitan/distributed/ACTIVATION_REMAT.md](../torchtitan/distributed/ACTIVATION_REMAT.md) & [torchtitan/distributed/activation_remat.py](../torchtitan/distributed/activation_remat.py) — 重点理解 `DefaultActivationRematConfig` 与 `FullActivationRematConfig` 的 `save_patterns` / `recompute_patterns`（注意 `torch_remat` 的 region 语义！）。
   - [torchtitan/distributed/ACTIVATION_STORE.md](../torchtitan/distributed/ACTIVATION_STORE.md) & [torchtitan/distributed/activation_store.py](../torchtitan/distributed/activation_store.py) — 看看异步卸载流（offload stream）和预取时机怎么避免阻塞计算流。
2. **Regional `local_compile` 与 CUDA Graph**：
   - [torchtitan/distributed/local_compile.py](../torchtitan/distributed/local_compile.py) — 精读 `@local_compile(region=...)` 与 `LocalCompileConfig`（结合第 03 章的 `rope.py` 回味为什么局部区域编译既能拿到融合加速，又能避免整图编译的动态形状/图断裂灾难）。
   - [torchtitan/distributed/ACCELERATOR_GRAPH.md](../torchtitan/distributed/ACCELERATOR_GRAPH.md) & [torchtitan/distributed/accelerator_graph.py](../torchtitan/distributed/accelerator_graph.py) — 理解 CUDA Graph 录制的静态地址要求、Warmup 步数与回放机制（回顾第 01 章日志里的 `Recorded CUDA graph forward_backward`！）。
3. **低精度量化（MXFP8 / NVFP4）**：
   - [torchtitan/quantization/README.md](../torchtitan/quantization/README.md) — 量化模块总览。
   - [torchtitan/quantization/mxfp8/README.md](../torchtitan/quantization/mxfp8/README.md) & [torchtitan/quantization/nvfp4/README.md](../torchtitan/quantization/nvfp4/README.md) — 理解微缩放块（microscaling block）格式以及为什么某些敏感模块（如 Embedding、LM Head、Router、尾部几层）需要保留高精度。
   - [torchtitan/config/transform/quantization.py](../torchtitan/config/transform/quantization.py) — 看量化如何通过 `Transform` 替换标准 `Linear`。

---

## 4. Colab 单卡动手实验

### 实验 7.1：对比无 Remat vs `FullActivationRematConfig` 的峰值显存与步耗时
在 Colab 上跑同一个 debug 模型（把 `num_tokens_per_microbatch_per_dp_rank` 略微调大），对比不开启重计算 vs 开启 `FullActivationRematConfig` 后的日志 `memory` 与 `tps`：

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
cat << 'EOF' > /tmp/ch07_remat_exp.py
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

def _base():
    cfg = llama3_debugmodel(attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    cfg.training.steps = 5
    return cfg

def no_remat():
    cfg = _base()
    cfg.activation_remat = None
    return cfg

def full_remat():
    cfg = _base()
    cfg.activation_remat = FullActivationRematConfig()
    return cfg
EOF

PYTHONPATH=/tmp MODULE=ch07_remat_exp CONFIG=no_remat NGPU=1 ./run_train.sh
PYTHONPATH=/tmp MODULE=ch07_remat_exp CONFIG=full_remat NGPU=1 ./run_train.sh
```

**观察重点**：
- 对比两组实验日志中 `memory: X.XXGiB`（显存下降多少？）和 `tps`（吞吐下降多少？）；
- 顺便观察 Step 1（触发编译 + CUDA Graph warmup）与 Step 2~5（录制完 CUDA Graph 后的稳态）之间 `tps` 的巨大跳变！

---

## 5. 验收思考题

1. 在 Activation Remat 中，为什么“选择性重计算（Selective/Regional Remat）”通常优于“全层重计算（Full AC）”？哪些算子（如 Attention / 大矩阵乘 vs Pointwise/Norm）更值得**保存**而不是**重算**？
2. 为什么 TorchTitan 倾向于按功能区域（如 `rope`、`loss`、`residual_sum_and_norm`、`fused_binary_activation`）使用 `local_compile`，而不是只写一句 `model = torch.compile(model)`？
3. CUDA Graph 能带来什么性能收益？为什么它要求“输入张量的形状与显存地址在每次回放时保持不变”，这与变长序列（varlen）之间会产生什么矛盾，框架是如何处理的？
4. MXFP8 / NVFP4 相比传统的 Per-Tensor FP8，引入“每 32 个（或 16 个）元素共享一个指数缩放因子（block scaling）”解决了什么核心痛点？

---

## 6. 个人笔记区

> （记录 `no_remat` vs `full_remat` 的显存和 TPS 实测数据，以及你对 CUDA Graph 的观察）
