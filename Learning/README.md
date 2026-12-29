# TorchTitan 训练框架深度架构学习计划

> **学习目标**：从 PyTorch 训练底层原理起步，逐层解剖现代大模型训练框架（TorchTitan）的完整工程与系统架构，能够独立读懂、调试、改造并设计大规模训练系统。
>
> **主线模型**：**Llama 3**（贯通通用 Dense 训练框架） + **DeepSeek V3**（攻克 MoE / Expert Parallel / MLA / MTP 前沿架构）
>
> **硬件适配**：全程兼容 **Colab 单卡（L4 / T4 / A100）** + TorchTitan 原生 **`COMM_BACKEND=fake`** 单卡模拟多卡并行拓扑。

---

## 1. 训练框架全景架构图

```mermaid
flowchart TB
    CLI["入口与启动\nrun_train.sh / torchrun / train.py"]
    CFG["配置与编排层\nConfigurable / ConfigLoader / Recipes / Transform / @override"]
    TR["训练总控\nTrainer (trainer.py)"]
    ENG["训练引擎\nTrainingEngine (training_engine.py)"]

    subgraph CORE["核心四大支柱"]
        direction LR
        DATA["数据与优化\nGrainDataLoader / Packing\nChunkedLoss / AdamW / DistMuon"]
        MODEL["模型抽象层\nBaseModel / Decoder / Attention / RoPE\nLlama 3 & DeepSeek V3 (MoE/MLA)"]
        DIST["N-D 分布式并行\nParallelismContext / DeviceMesh\nspmd_types / FSDP2 / TP / PP / CP / EP"]
        PERF["显存与性能优化\nActivationRemat / Offload\nlocal_compile / CUDA Graph / MXFP8 & NVFP4"]
    end

    subgraph OPS["工程可靠性与拓展"]
        direction LR
        CKPT["分布式 Checkpointing\ntorch_checkpointing / DCP / HF Adapter"]
        OBS["可观测与调试\nMetrics / Profiler / SDC 检测 / fake backend / TorchFT"]
        EXT["可选拓展\nSFT / LoRA / TitanRL (vLLM协同) / VLM & FLUX"]
    end

    CLI --> CFG --> TR --> ENG
    ENG --> DATA
    ENG --> MODEL
    ENG --> DIST
    ENG --> PERF
    TR --> CKPT
    TR --> OBS
    ENG -.-> EXT
```

---

## 2. 阶段里程碑与章节地图

按**阶段里程碑**推进（不绑死日历，完成一章的「源码走读 + 动手实验 + 验收思考题」即勾选打卡）：

### 阶段一：地基搭建（从 PyTorch 原理到跑通最小训练闭环）
- [ ] **[00 前置基础：PyTorch 训练闭环、显存解剖与集合通信原语](./00_prerequisites_pytorch_and_distributed.md)**
  - *里程碑*：能算清楚一次训练的显存开销（参数/梯度/优化器/激活），理解 AllReduce / AllGather / ReduceScatter / AllToAll 与 `DeviceMesh` / `DTensor`。
- [ ] **[01 框架总控：从 `run_train.sh` 到 `Trainer` 与 `TrainingEngine`](./01_lifecycle_and_training_loop.md)**
  - *里程碑*：画出一次完整 `train_step()` 的调用链，分清 `Trainer`（作业编排）与 `TrainingEngine`（数值执行）的职责边界。
- [ ] **[02 配置系统：`Configurable`、Python Recipe、Transform 与 `@override`](./02_config_recipes_and_overrides.md)**
  - *里程碑*：理解为什么 TorchTitan 用 Python 函数替代复杂 YAML/CLI 标志，能独立写一个自定义 Recipe 与 `@override`。

### 阶段二：模型、数据与单机训练核心组件
- [ ] **[03 模型抽象层：`BaseModel`、`Decoder`、Attention/RoPE 与 Llama 3 精读](./03_model_architecture_and_llama3.md)**
  - *里程碑*：理清模型定义与分布式切分如何解耦（`ShardingConfig`），读懂 Llama 3 从 Token Embedding 到 LM Head 的完整前向路径。
- [ ] **[04 数据管线、Loss 与优化器：`GrainDataLoader`、`ChunkedLoss` 与 `Optim`](./04_data_loss_and_optimizer.md)**
  - *里程碑*：理解序列 Packing、可断点续训的数据加载状态、Chunked CrossEntropy 省显存原理，以及 AdamW / BF16 优化器状态与 CPU Offload。

### 阶段三：大规模分布式并行（框架核心壁垒）
- [ ] **[05 分布式基石：`ParallelismContext`、`spmd_types` 与 FSDP2](./05_parallelism_foundation_spmd_and_fsdp2.md)**
  - *里程碑*：读懂 N-D `DeviceMesh` 如何构建、声明式 `spmd_types` 如何在边界校验张量分布、FSDP2 如何管理参数分片与预取生命周期。
- [ ] **[06 N-D 并行组合：TP（Async TP）、PP（1F1B/Interleaved）与 CP](./06_nd_parallelism_tp_pp_cp.md)**
  - *里程碑*：掌握 4D/5D 并行各自切分什么维度、引入什么通信、在什么场景组合使用，并用 `COMM_BACKEND=fake` 在单卡上验证 8~32 卡拓扑。

### 阶段四：显存压榨、编译优化与工程可靠性
- [ ] **[07 显存与极致性能：Activation Remat、Offload、`local_compile`、CUDA Graph 与低精度量化](./07_memory_compile_and_quantization.md)**
  - *里程碑*：理解激活重计算（Selective/Regional）、激活 CPU 卸载、区域编译、CUDA Graph 录制，以及 MXFP8 / NVFP4 量化在训练中的落地机制。
- [ ] **[08 工程可靠性：Checkpointing、可观测性、`fake` 调试与 TorchFT 容错](./08_checkpointing_observability_and_debugging.md)**
  - *里程碑*：掌握异步分布式 Checkpoint 与 Hugging Face 权重双向转换、MFU/TPS/显存指标统计、静默数据损坏（SDC）检测以及高效排障工作流。

### 阶段五：前沿架构进阶与可选拓展
- [ ] **[09 进阶实战：MoE 架构、Expert Parallel（DeepEP/Dist-MoE）与 DeepSeek V3 精读](./09_moe_and_deepseek_v3.md)**
  - *里程碑*：以 DeepSeek V3 为载体吃透 MLA（Multi-head Latent Attention）、MoE Router + Token Dispatch + EP 通信以及 Multi-Token Prediction（MTP）。
- [ ] **[10 可选拓展：SFT / LoRA、TitanRL（训练与 vLLM 协同）与多模态（VLM / FLUX）](./10_extensions_titanrl_and_multimodal.md)**
  - *里程碑*：建立从预训练到后训练（SFT/RL）以及视觉/生图模型的统一框架视角，理解 TitanRL 的 Bitwise Parity 设计哲学。

---

## 3. Colab 环境与实验速查表

### 每次启动新 Colab 会话
```bash
bash /content/drive/MyDrive/Colab_ssh_projects/project_torchtitan/setup.sh
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
```

### 常用调试命令
1. **查看任意 Recipe 解析后的完整配置（不启动训练、不占 GPU）**：
   ```bash
   python -m torchtitan.train \
     --module torchtitan_recipes.tests.models.llama3 \
     --config llama3_debugmodel \
     --print-config
   ```
2. **L4 / A100 / H100（Ampere/Ada+ 显卡）直接跑默认 Debug 模型**：
   ```bash
   NGPU=1 ./run_train.sh
   ```
3. **Tesla T4（Turing `sm_75`）适配提示**：
   - T4 不支持 FlashAttention（`varlen`）与原生 `bfloat16` Inductor 编译；
   - 在 T4 上实跑训练时，把自定义 Recipe 里的 `attn_backend` 设为 `"flex"`、`cfg.precision.param_dtype = "float32"` 即可跑通完整训练闭环（详见第 01、02 章实验）。
4. **单卡模拟多卡并行拓扑（不建 NCCL 通信，仅校验 Mesh / Sharding / Shape / 显存）**：
   ```bash
   NGPU=8 COMM_BACKEND=fake MODULE=<你的模块> CONFIG=<你的配置> ./run_train.sh
   ```

---

## 4. 建议学习方法

1. **先画图再读代码**：每章先看架构图与核心问题，带着问题按「源码精读路径」自顶向下跳转，不要陷入单个工具函数的细枝末节。
2. **必做动手实验**：每一章都设计了 Colab 单卡可跑的实验，用 `--print-config`、`COMM_BACKEND=fake` 或打印张量 `shape` / `DTensor placements` 来把抽象概念变成肉眼可见的数据。
3. **费曼输出**：学完一章后，复制一份 [notes_template.md](./notes_template.md) 或直接写在每章末尾的「个人笔记区」，尝试用自己的话回答所有「验收思考题」，再把笔记 commit 到你的 `my_learning` 分支长期沉淀。
