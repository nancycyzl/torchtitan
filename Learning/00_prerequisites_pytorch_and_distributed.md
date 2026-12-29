# 00 前置基础：PyTorch 训练闭环、显存解剖与集合通信原语

> **定位**：进入 TorchTitan 源码前的地基章节。理解“为什么训练一个大模型需要一整套复杂框架”，把后续看到的 FSDP、TP、PP、Activation Checkpointing、Mixed Precision 全部还原成最底层的**显存账本**与**通信原语**。

---

## 1. 学习目标

- 彻底理清 PyTorch 单步训练的 5 个阶段：前向（Forward）→ 计算 Loss → 反向（Autograd Backward）→ 梯度裁剪 → 优化器更新（Optimizer Step）。
- 会手算一个参数量为 $\Phi$ 的模型在混合精度（BF16 + FP32 AdamW）下的**静态显存**与**动态激活显存**。
- 直观理解 4 个核心集合通信原语：`AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll`，以及它们分别对应哪种并行策略。
- 理解 PyTorch 现代分布式抽象：`ProcessGroup`、`DeviceMesh`、`DTensor`（`Shard` / `Replicate` / `Partial`）。

---

## 2. 核心原理与架构图

### 2.1 一张 GPU 的显存到底被谁吃掉了？

```mermaid
flowchart LR
    MEM["GPU 显存组成"] --> STATIC["静态显存（与 Batch / SeqLen 无关）"]
    MEM --> DYNAMIC["动态显存（随 Batch × SeqLen × Layers 增长）"]

    STATIC --> P["模型参数 Weights\nFP32: 4Φ / BF16: 2Φ"]
    STATIC --> G["梯度 Gradients\nBF16: 2Φ / FP32: 4Φ"]
    STATIC --> O["优化器状态 AdamW\nMaster Weight(4Φ) + m(4Φ) + v(4Φ) = 12Φ"]

    DYNAMIC --> ACT["前向保存的激活值 Activations\n反向求导必须用到"]
    DYNAMIC --> TMP["临时缓冲区 / 通信 Buffer / 显存碎片\nCUDA Caching Allocator"]
```

> **核心公式（混合精度 AdamW 静态显存估算）**：
> - 未分片单卡：参数（2B）+ 梯度（2B）+ FP32 Master Weights（4B）+ 一阶矩 `m`（4B）+ 二阶矩 `v`（4B）≈ **16 字节 / 参数**（若梯度用 FP32 规约则约 18 字节）。
> - 一个 **7B** 模型仅静态显存就需要 `7e9 × 16 B ≈ 112 GB`，远超单张 L4（24 GB）或 A100（80 GB）！
> - **框架存在的第一性原理**：
>   - 静态显存放不下 → **FSDP / ZeRO**（切分参数/梯度/优化器）、**TP**（切分单层矩阵）、**PP**（切分层）；
>   - 动态激活显存放不下 → **Activation Checkpointing（Remat）**、**Activation Offloading**、**CP（切分序列）**；
>   - 算力利用率（MFU）太低 → **`torch.compile` 算子融合**、**Flash/Flex Attention**、**CUDA Graph**、**MXFP8/NVFP4 低精度**、**通信计算重叠（Overlap）**。

### 2.2 四大集合通信原语与并行映射

| 通信原语 | 直观语义（假设 $N$ 张卡） | 在训练框架中的典型角色 |
| --- | --- | --- |
| **Broadcast** | Rank 0 把一份数据发给所有卡 | 初始化权重同步 |
| **AllReduce** | 每卡一份张量求和（或平均），结果每卡都有一份完整副本 | DDP 梯度同步、TP 前向/反向输出归约（`AllReduce = ReduceScatter + AllGather`） |
| **AllGather** | 每卡拿一小块分片，拼出完整张量发给每卡 | **FSDP2 前向/反向前临时收集完整参数**、CP 收集 KV |
| **ReduceScatter** | 每卡有一份完整梯度，求和后再按块切分，每卡只留自己那一块 | **FSDP2 反向后把梯度归约并直接分片**、Sequence Parallel |
| **AllToAll** | 每卡把数据按目标卡切块，互相交换各自对应那一块 | **MoE Expert Parallel（Token Dispatch / Combine）**、Ulysses CP |

### 2.3 `DeviceMesh` 与 `DTensor`（PyTorch 原生并行的统一语言）

- **`DeviceMesh`**：把一维的 `0 .. N-1` 张卡组织成多维网格，例如 8 张卡切成 `dp=2 × tp=4` 的 2D 网格，每个维度自动创建对应的 `ProcessGroup`。
- **`DTensor`（Distributed Tensor）**：把一个逻辑上的大张量分布到 `DeviceMesh` 上，用 `Placement` 描述每个维度怎么放：
  - `Shard(dim)`：沿张量的第 `dim` 维均分到该 Mesh 轴的各卡上；
  - `Replicate()`：该 Mesh 轴上每张卡都存一份完全相同的副本；
  - `Partial()`：每张卡存的是部分求和结果（还需要一次 `AllReduce` 或 `ReduceScatter` 才能变成真实值）。

---

## 3. 建议精读路径

本章节不要求深入 TorchTitan 业务代码，先浏览以下少量入口文件建立直觉：
1. [README.md](../README.md) — 通读前 160 行，对 TorchTitan 的能力版图有全局印象。
2. [torchtitan/distributed/README.md](../torchtitan/distributed/README.md) — 快速浏览分布式模块总览。
3. [torchtitan/distributed/PARALLELISM_CONTEXT.md](../torchtitan/distributed/PARALLELISM_CONTEXT.md) — 只看前两节，看看框架怎么组织多维 Mesh。

---

## 4. Colab 单卡动手实验

### 实验 0.1：亲手测量一次 PyTorch 训练 Step 的显存账本
激活环境后运行下面这段脚本，亲眼观察**参数、前向激活、反向梯度、AdamW 优化器状态**各自占了多少 MB 显存：

```bash
source /opt/tt_env/venv/bin/activate
python - << 'EOF'
import torch, torch.nn as nn

def mem(tag):
    torch.cuda.synchronize()
    print(f"{tag:28s}: alloc={torch.cuda.memory_allocated()/1e6:7.1f} MB | peak={torch.cuda.max_memory_allocated()/1e6:7.1f} MB")

torch.cuda.reset_peak_memory_stats()
# 约 100M 参数的简单 MLP（FP32 下单参数就需要 ~400 MB）
model = nn.Sequential(*[nn.Linear(2048, 2048, bias=False) for _ in range(24)]).cuda()
mem("1. After model init (fp32)")

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
x = torch.randn(32, 2048, device="cuda")
y = model(x)
mem("2. After forward (acts)")

loss = y.pow(2).mean()
loss.backward()
mem("3. After backward (grads)")

opt.step()
mem("4. After AdamW step (m+v)")

opt.zero_grad(set_to_none=True)
mem("5. After zero_grad")
EOF
```

**观察重点**：
- 对比第 1 步到第 4 步：`alloc` 为什么从 ~400 MB 暴涨到 ~1600 MB（正好是 4 倍：权重 + 梯度 + AdamW `exp_avg` + `exp_avg_sq`）？
- 观察 `set_to_none=True` 如何释放梯度显存。

### 实验 0.2：在单卡上用 `FakeStore` 体验 `DeviceMesh` 与 `DTensor`
不需要多卡，直接在单进程里验证 PyTorch `DTensor` 的三种 Placement：

```bash
python - << 'EOF'
import torch
from torch.distributed.tensor import DTensor, Shard, Replicate
from torch.testing._internal.distributed.fake_pg import FakeStore
import torch.distributed as dist

store = FakeStore()
dist.init_process_group(backend="fake", rank=0, world_size=8, store=store)
mesh = dist.device_mesh.init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))
print("2D Mesh:", mesh)
print("DP sub-mesh:", mesh["dp"], "TP sub-mesh:", mesh["tp"])

# 构造一个逻辑形状 (16, 32) 的 DTensor，在 dp 上 Shard(0)，在 tp 上 Shard(1)
local = torch.randn(8, 8, device="cuda")
dt = DTensor.from_local(local, mesh, placements=[Shard(0), Shard(1)])
print("Global shape:", dt.shape, "| Local shape:", dt.to_local().shape, "| Placements:", dt.placements)
dist.destroy_process_group()
EOF
```

---

## 5. 验收思考题

1. 为什么在混合精度训练中，模型前向计算用 BF16（2 字节），优化器状态通常还要保留 FP32 的主权重（Master Weights）和一/二阶矩？
2. `AllReduce` 为什么等价于 `ReduceScatter` 紧接一次 `AllGather`？FSDP 相比 DDP 在通信总量上有没有变多？
3. 在什么场景下，即使静态显存能塞进一张卡，依然会 OOM（Out of Memory）？应该用什么技术解决？
4. `DTensor` 的 `Shard(0)` 和 `Replicate()` 分别表达什么含义？如果把一个 `(B, S, H)` 张量在 `dp` 轴 `Shard(0)`、在 `tp` 轴 `Replicate()`，每张卡本地看到的 shape 是什么？

---

## 6. 个人笔记区

> （学完本章后可在此记录你的推算过程、实验输出与疑问）
