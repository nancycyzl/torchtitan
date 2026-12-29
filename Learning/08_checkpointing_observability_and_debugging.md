# 08 工程可靠性：Checkpointing、可观测性、`fake` 调试与 TorchFT 容错

> **定位**：在大规模集群上训练几周，机器必挂、显存可能泄漏、甚至可能出现肉眼看不出的硬件静默数据损坏（SDC）。这一章学习训练框架的“基础设施与运维护城河”。

---

## 1. 学习目标

- 掌握分布式 Checkpointing（`torch_checkpointing` / PyTorch DCP）的核心难题：如何让 **N 卡并行切分保存的权重，能在 M 卡（不同并行拓扑）下无缝 Reshard 加载**，以及异步保存（Async Checkpointing）如何不阻塞训练。
- 理解 `StateDictAdapter` 如何打通训练内部格式与 Hugging Face `safetensors` 生态。
- 读懂可观测性体系：`MetricsProcessor`（Loss / Grad Norm / Memory / TPS / TFLOPS / MFU 计算）、`KinetoTraceProfiler`（Chrome Trace 性能分析）、结构化 JSONL 日志以及 **Silent Data Corruption（SDC）检测与复现**。
- 掌握 [docs/debugging.md](../docs/debugging.md) 中的工程排障工作流（`fake`、`real_pp_fake_spmd`、内存快照对比）并了解 `TorchFT` 弹性容错设计。

---

## 2. 分布式 Checkpoint 与 Reshard 原理图

```mermaid
flowchart LR
    subgraph SAVE["保存时：8 卡 (FSDP=4, TP=2)"]
        R0["Rank 0..7 各自持有\nDTensor 分片参数 + 优化器状态\n+ GrainDataLoader 状态"]
    end
    DCP["分布式存储层\n(torch_checkpointing / PyTorch DCP)\n按全局逻辑张量坐标记录 Metadata\n支持后台线程异步写盘"]
    subgraph LOAD["恢复时：16 卡 (FSDP=8, TP=2) 或导出 HF"]
        NEW["新拓扑自动按坐标 Reshard 读取"]
        HF["StateDictAdapter\n→ 导出标准 HF safetensors"]
    end

    SAVE -->|"Async Save"| DCP
    DCP -->|"Elastic Reshard"| NEW
    DCP -->|"Export"| HF
```

---

## 3. 核心源码精读路径（按顺序读）

1. **Checkpointing**：
   - [torchtitan/components/checkpointer/README.md](../torchtitan/components/checkpointer/README.md) — 必读！讲清 DCP、`torch_checkpointing` 与异步保存机制。
   - [torchtitan/components/checkpointer/base.py](../torchtitan/components/checkpointer/base.py) & [torchtitan/components/checkpointer/torch_checkpointing.py](../torchtitan/components/checkpointer/torch_checkpointing.py) — 看 `Stateful` 对象（`TrainingEngine`、`GrainDataLoader`、`Trainer` 状态）如何被统一收集与落盘。
2. **可观测性（Metrics / Profiler / SDC）**：
   - [torchtitan/observability/README.md](../torchtitan/observability/README.md) & [torchtitan/observability/METRICS.md](../torchtitan/observability/METRICS.md) — 了解指标体系和 **MFU（Model FLOPs Utilization）** 到底是怎么算出来的。
   - [torchtitan/observability/metrics.py](../torchtitan/observability/metrics.py) & [torchtitan/models/common/flops.py](../torchtitan/models/common/flops.py) — 读懂 FLOPs 估算公式（$6 \cdot N \cdot D$ 加上 Attention 二次项）。
   - [torchtitan/observability/profiler.py](../torchtitan/observability/profiler.py) — 看看如何按步数开启 PyTorch Kineto Trace 和 CUDA Memory Snapshot。
   - [torchtitan/observability/SILENT_DATA_CORRUPTION.md](../torchtitan/observability/SILENT_DATA_CORRUPTION.md) & [torchtitan/observability/sdc_replayer.py](../torchtitan/observability/sdc_replayer.py) — 了解大规模训练中“GPU 计算静默出错但进程不崩溃”是怎么被捕捉和离线重放定位的。
3. **调试与容错**：
   - [docs/debugging.md](../docs/debugging.md) — 完整精读 `fake` 模式、`real_pp_fake_spmd` 模式和显存调试流程。
   - [torchtitan/experiments/torchft/README.md](../torchtitan/experiments/torchft/README.md)（如存在，或浏览 `torchtitan/experiments/torchft/`）— 了解节点故障时的在线容错思路。

---

## 4. Colab 单卡动手实验

### 实验 8.1：开启 Checkpointing，测试“保存 → 中断 → 断点续训”闭环
在临时目录 `/tmp/ch08_ckpt_run` 跑 4 步并每 2 步存一次 Checkpoint，然后验证目录结构和从 Step 2 恢复继续跑到 Step 4，对比两次的 Loss 曲线是否衔接一致！

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
cat << 'EOF' > /tmp/ch08_ckpt_recipe.py
from torchtitan.components.checkpointer import Checkpointer
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

def llama3_ckpt_demo():
    cfg = llama3_debugmodel(attn_backend="flex")
    cfg.precision.param_dtype = "float32"
    cfg.training.steps = 4
    cfg.checkpointer = Checkpointer.Config(
        enable=True,
        folder="checkpoint",
        interval=2,
        last_save_model_only=False,
    )
    return cfg
EOF

rm -rf /tmp/ch08_out
PYTHONPATH=/tmp MODULE=ch08_ckpt_recipe CONFIG=llama3_ckpt_demo NGPU=1 ./run_train.sh --output-dir /tmp/ch08_out
ls -la /tmp/ch08_out/checkpoint
```

### 实验 8.2：开启 Kineto Profiler 导出 Trace
在自定义 Recipe 里启用 `KinetoTraceProfiler`，在 Step 3 录制 1 步 Trace，下载 `.json` 文件并在浏览器打开 `https://ui.perfetto.dev` 亲眼看每一条 CUDA Kernel（GEMM、FlexAttention、NCCL、AdamW）的时间线！

---

## 5. 验收思考题

1. 为什么传统 `torch.save(model.state_dict())` 无法扩展到千卡训练？PyTorch DCP / `torch_checkpointing` 是通过哪两个关键机制解决“写盘慢”和“换拓扑恢复难”的？
2. 异步 Checkpointing（先把 GPU 状态拷贝到 CPU pinned memory，再由后台线程写盘）存在什么并发一致性风险？在下一步 `optimizer.step()` 修改权重之前必须同步哪一步？
3. MFU（Model FLOPs Utilization）与 HFU（Hardware FLOPs Utilization）的区别是什么？为什么开启 Activation Remat 后，HFU 可能很高但 MFU 会有所下降？
4. 什么是静默数据损坏（Silent Data Corruption, SDC）？为什么它在万卡集群里是真实存在的工程噩梦？

---

## 6. 个人笔记区

> （记录你的 Checkpoint 目录结构、续训 Loss 对比以及 Perfetto Trace 截图/发现）
