# 01 框架总控：从 `run_train.sh` 到 `Trainer` 与 `TrainingEngine`

> **定位**：先建立“全局鸟瞰视角”——看清 TorchTitan 怎么把一个训练作业启动起来，又如何把**作业编排（Trainer）**与**核心训练执行（TrainingEngine）**解耦。

---

## 1. 学习目标

- 理解 `run_train.sh` 如何通过 `torchrun`（以及 `COMM_BACKEND=fake` 单进程模式）拉起分布式训练。
- 理清 `train.py` → `Trainer` → `TrainingEngine` 三层启动与初始化顺序（为什么必须按固定顺序初始化：Mesh → Model → Sharding/Parallelism → Optimizer → Checkpoint Load）。
- 完整走读一次 `trainer.train_step()` 与 `engine.forward_backward()` 的执行链路。
- 理解为什么把 `TrainingEngine` 独立出来（不仅给预训练 `Trainer` 用，还可以被 `TitanRL` 等上层任务直接复用）。

---

## 2. 架构与调用链图

```mermaid
sequenceDiagram
    participant SH as run_train.sh / torchrun
    participant MAIN as torchtitan/train.py
    participant TR as Trainer (trainer.py)
    participant ENG as TrainingEngine (training_engine.py)
    participant DATA as GrainDataLoader
    participant CKPT as Checkpointer

    SH->>MAIN: 启动进程 (--module, --config, --override)
    MAIN->>MAIN: ConfigLoader().load() 解析完整 Trainer.Config
    MAIN->>TR: config.build() 实例化 Trainer
    TR->>TR: init_distributed() / ParallelismContext
    TR->>ENG: engine_config.build()
    ENG->>ENG: 1. Meta Device 构建模型<br/>2. 应用并行(PP/TP/CP/EP/FSDP2)与 Remat/Compile<br/>3. 实体化参数 & init_states()<br/>4. 构建 Optimizer & LR Scheduler
    TR->>DATA: 构建 GrainDataLoader
    TR->>CKPT: 加载 Checkpoint (若存在)

    loop step = 1 .. total_steps
        TR->>DATA: next(data_iterator) 取 batch
        TR->>ENG: forward_backward(batch, ...)
        ENG-->>TR: ForwardBackwardResult (loss, metrics)
        TR->>ENG: step_optimizer() (梯度裁剪 + optim.step + zero_grad)
        TR->>TR: 记录 Metrics / Profiler / 定期 GC / Checkpoint
    end
```

### 职责边界一览
| 组件 | 核心文件 | 核心职责 |
| --- | --- | --- |
| **启动脚本** | [run_train.sh](../run_train.sh) | 封装 `torchrun` 参数、`PYTORCH_ALLOC_CONF`、`COMM_BACKEND=fake` 分支 |
| **入口函数** | [torchtitan/train.py](../torchtitan/train.py) | 加载配置、构建 `Trainer`、执行 `trainer.train()`、退出时清理进程组 |
| **作业总控** | [torchtitan/trainer.py](../torchtitan/trainer.py) | 拥有外层训练循环、DataLoader、Validator、Checkpointer、Metrics/Profiler、GC |
| **数值引擎** | [torchtitan/training_engine.py](../torchtitan/training_engine.py) | 拥有模型分片（`model_parts`）、Parallelism 应用、Loss、Optimizer/LR、Accelerator Graph、单步 `forward_backward` 与 `step_optimizer` |

---

## 3. 核心源码精读路径（按顺序读）

1. **[run_train.sh](../run_train.sh)**（55 行）
   - 关注环境变量：`NGPU`、`MODULE`、`CONFIG`、`ENTRYPOINT`、`COMM_BACKEND`、`PYTORCH_ALLOC_CONF=expandable_segments:True`。
2. **[torchtitan/train.py](../torchtitan/train.py)**（约 80 行）
   - 入口极简：重点看 `ConfigLoader().load()` 和 `config.build()` 如何把纯数据配置对象变成运行中的 `Trainer`。
3. **[torchtitan/trainer.py](../torchtitan/trainer.py)**
   - 精读 `Trainer.Config` 的字段列表（一眼看全整个框架由哪些可插拔组件构成）。
   - 精读 `Trainer.__init__()`（初始化顺序非常关键！）与 `Trainer.train()` / `Trainer.train_step()`。
4. **[torchtitan/training_engine.py](../torchtitan/training_engine.py)**
   - 精读 `TrainingEngine.__init__()`：重点关注 **Meta Device 建模型 → 并行化 → 分配显存并初始化参数** 的“延迟实体化”流程（没有这一步，单卡根本放不下 70B/671B 模型再去切分！）。
   - 精读 `forward_backward()`、`_forward_backward_body()`、`_non_pp_forward_backward_microbatch()` 与梯度累积逻辑。
5. **[torchtitan/tools/garbage_collector.py](../torchtitan/tools/garbage_collector.py)**
   - 看看为什么大规模分布式训练要关闭 Python 自动 GC、改为按固定步数手动同步触发 GC（避免各卡 GC 时机不一致导致通信长尾卡顿！）。

---

## 4. Colab 单卡动手实验

### 实验 1.1：用 `--print-config` 透视 `Trainer.Config` 全景
```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
python -m torchtitan.train \
  --module torchtitan_recipes.tests.models.llama3 \
  --config llama3_debugmodel \
  --print-config | head -n 80
```
**观察重点**：对照 `Trainer.Config` 的字段，识别哪些属于 `Trainer`（如 `dataloader`、`metrics`、`checkpointer`），哪些被透传进了 `TrainingEngine`（如 `model`、`optim`、`parallelism`、`precision`）。

### 实验 1.2：在 Colab 上跑通完整 5 步训练并阅读结构化日志
- 如果你在 **L4 / A100** 上，直接运行：
  ```bash
  NGPU=1 ./run_train.sh
  ```
- 如果你在 **Tesla T4** 上，创建一个临时调试脚本跑通 `flex` + `float32`：
  ```bash
  cat << 'EOF' > /tmp/ch01_t4_demo.py
  from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel
  def demo():
      cfg = llama3_debugmodel(attn_backend="flex")
      cfg.precision.param_dtype = "float32"
      cfg.training.steps = 5
      return cfg
  EOF
  PYTHONPATH=/tmp MODULE=ch01_t4_demo CONFIG=demo NGPU=1 ./run_train.sh
  ```
- 训练结束后，查看输出目录 `outputs/structured_logs/` 下的 `.jsonl` 文件，对照每一步记录的字段。

---

## 5. 验收思考题

1. 为什么在 `TrainingEngine` 里必须先在 `meta` 设备上构建模型、应用切分策略，最后才把参数实体化到 GPU 上？如果先在 CPU/GPU 上构建完整模型再切分，会发生什么？
2. `Trainer` 和 `TrainingEngine` 为什么要拆成两个类？如果把它们合并成一个大类，做 SFT 或 RL（如 TitanRL）时会遇到什么麻烦？
3. 分布式训练中，为什么 Python 默认的自动垃圾回收（GC）会导致多卡训练速度抖动？TorchTitan 是如何解决这个问题的？
4. 一次 `train_step` 里如果 `gradient_accumulation_steps > 1`，梯度清零、梯度同步、梯度裁剪、优化器 step 分别在什么时机触发？

---

## 6. 个人笔记区

> （在此记录你画的 `Trainer` / `TrainingEngine` 初始化顺序与实验观察）
