# 04 数据管线、Loss 与优化器：`GrainDataLoader`、`ChunkedLoss` 与 `Optim`

> **定位**：训练框架不仅是“模型 + 并行”，数据供给不能饿死 GPU、词表 CrossEntropy 不能撑爆显存、优化器状态必须可分片/可省显存/可精确断点续训。本章吃透这三个核心组件。

---

## 1. 学习目标

- 理解 `GrainDataLoader` 如何实现**序列打包（Packing）**、多数据集混合与**确定性断点续训（Checkpointable Data State）**。
- 理解 `ChunkedLossWrapper` 如何把大词表（如 128K vocab）的 `LM Head + CrossEntropy` 分块计算，避免 `[B*S, Vocab]` 的巨型 logits 张量直接 OOM。
- 理解 `OptimizersContainer` 如何按正则模式（`pattern`）给不同参数配置不同优化器（如 AdamW vs Muon/DistMuon），以及 **BF16 优化器状态**与 **CPU Offloaded Moments** 的省显存原理。

---

## 2. 核心原理图

### 2.1 数据打包（Packing）vs 传统 Padding
```text
传统 Padding（浪费算力）:
  Seq1: [t1, t2, t3, PAD, PAD, PAD]
  Seq2: [t4, t5, PAD, PAD, PAD, PAD]

TorchTitan Packing（配合 varlen/flex attention 屏蔽跨文档注意力）:
  Packed: [t1, t2, t3 | t4, t5 | t6]
  pos:    [ 0,  1,  2 |  0,  1 |  0]   <-- positions 重置，无跨文档泄漏！
```

### 2.2 Chunked Loss 省显存原理
- 假设一次微批次有 `T = 16,384` 个 token，Llama 3 词表 `V = 128,256`，FP32 logits 仅前向就需要 `16384 × 128256 × 4 B ≈ 8.4 GB`（反向还需要保存中间梯度，轻松突破 16 GB！）。
- **`ChunkedLossWrapper`** 把 `T` 切成若干小块（例如每块 2048 token），逐块做线性投影 + CrossEntropy + 反向累加梯度，峰值显存直接缩小 $K$ 倍！

---

## 3. 核心源码精读路径（按顺序读）

1. **数据管线（Grain）**：
   - [torchtitan/components/data/README.md](../torchtitan/components/data/README.md) — 数据系统总览。
   - [torchtitan/components/data/loader.py](../torchtitan/components/data/loader.py) — `GrainDataLoader` 如何按 DP Rank 切分数据并暴露 `state_dict()` / `load_state_dict()`。
   - [torchtitan/components/data/packing.py](../torchtitan/components/data/packing.py) — `ConcatThenSplitPackingConfig` 与 `FirstFitPackingConfig` 两种打包策略对比。
   - [torchtitan/components/data/collators.py](../torchtitan/components/data/collators.py) & [torchtitan/components/data/text_datasets.py](../torchtitan/components/data/text_datasets.py) — 看清打包后输出的 `inputs`、`labels`、`positions`、`cu_seqlens` 长什么样。
2. **Loss 计算**：
   - [torchtitan/components/loss.py](../torchtitan/components/loss.py) — 精读 `CrossEntropyLoss` 与 `ChunkedLossWrapper`。
3. **优化器与学习率调度**：
   - [torchtitan/components/optim/optim.py](../torchtitan/components/optim/optim.py) & [torchtitan/components/optim/optimizer.py](../torchtitan/components/optim/optimizer.py) — `OptimizersContainer` 的多优化器路由与梯度裁剪。
   - [torchtitan/components/optim/lr_scheduler.py](../torchtitan/components/optim/lr_scheduler.py) — Warmup-Stable-Decay（WSD）调度器实现。
   - [torchtitan/components/optim/BF16_OPTIMIZER_STATES.md](../torchtitan/components/optim/BF16_OPTIMIZER_STATES.md) & [torchtitan/components/optim/CPU_OFFLOADED_MOMENTS.md](../torchtitan/components/optim/CPU_OFFLOADED_MOMENTS.md) — 精读两种降低优化器显存的工程方案。

---

## 4. Colab 单卡动手实验

### 实验 4.1：实际取出一个 `GrainDataLoader` Batch 并检查 Packing 与 Checkpoint 状态
```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
python - << 'EOF'
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

cfg = llama3_debugmodel()
tokenizer = cfg.tokenizer.build(hf_assets_path=cfg.hf_assets_path) if hasattr(cfg, "tokenizer") and cfg.tokenizer else None
# 直接用 Trainer 的内部构建方式检查 dataloader 输出字段
from torchtitan.components.tokenizer import HuggingFaceTokenizer
tok = HuggingFaceTokenizer(cfg.hf_assets_path)
dl = cfg.dataloader.build(dp_world_size=1, dp_rank=0, tokenizer=tok, seq_len=cfg.model.max_context_length)
it = iter(dl)
batch = next(it)
print("Batch type:", type(batch))
if isinstance(batch, tuple):
    inp, labels = batch
    print("Input keys:", list(inp.keys()) if isinstance(inp, dict) else type(inp))
    for k, v in (inp.items() if isinstance(inp, dict) else []):
        print(f"  {k}: shape={getattr(v, 'shape', None)} dtype={getattr(v, 'dtype', None)}")
    print(f"  labels: shape={labels.shape} dtype={labels.dtype}")
sd = dl.state_dict()
print("Dataloader state_dict keys:", list(sd.keys()))
EOF
```

### 实验 4.2：对比普通 CrossEntropy vs `ChunkedLossWrapper` 的显存峰值
写一个 20 行脚本模拟 `T=8192, D=2048, V=65536` 的 LM Head + CrossEntropy，直观对比全量计算与分块计算的 `max_memory_allocated()` 差距。

---

## 5. 验收思考题

1. 为什么大规模预训练里，DataLoader 必须支持 `state_dict()`？如果训练在第 50,000 步挂掉重启，DataLoader 从头读数据会带来什么问题？
2. `ConcatThenSplit` 和 `FirstFit` 两种序列 Packing 策略各自有什么优缺点？在长文档和短文档混合的数据集中分别表现如何？
3. `ChunkedLossWrapper` 为什么能大幅降低峰值显存？它的代价是什么（计算图、通信或速度方面）？
4. 为什么现代大模型训练常常对 2D 权重矩阵用 Muon、对 Embedding / Norm / LM Head 用 AdamW？`OptimizersContainer` 是通过什么机制优雅支持混合优化器的？

---

## 6. 个人笔记区

> （记录你的 Batch 字段观察、ChunkedLoss 显存对比数据和思考）
