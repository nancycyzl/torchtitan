# 10 可选拓展：SFT / LoRA、TitanRL（训练与 vLLM 协同）与多模态（VLM / FLUX）

> **定位**：完成前 10 章后，你已经掌握了现代大模型**预训练框架**的全部核心架构。本章作为拓展视野，看看 TorchTitan 如何用“同一套模型定义与训练引擎”横向延伸到 **后训练（SFT / LoRA / RL）** 和 **多模态（VLM / 文生图 FLUX）**。

---

## 1. 学习目标

- **SFT 与 LoRA**：理解预训练框架切换到指令微调（Chat Dataset、只对 Assistant 回复算 Loss 的 Mask 机制、LoRA 低秩适配器）只需要改动哪些模块。
- **TitanRL（后训练强化学习架构）**：
  - 理解 RL 训练（如 GRPO / DAPO）为什么比预训练复杂得多：需要**推理引擎（vLLM Generator）做 Rollout 生成** + **Reward/Verifier 打分** + **Trainer 策略更新** + **高频权重同步（Weight Transport）**；
  - 理解 TitanRL 的两大核心架构卖点：**Unified Model Definition**（训练和 vLLM 复用同一份模型与 Kernel）和 **Bitwise Parity（Batch-Invariant Mode）**（消除训练/推理数值漂移导致的 on-policy 调试黑盒）。
- **多模态扩展**：
  - 了解 VLM（如 Qwen3.5/3.8、Muse Glimmer）如何把 `VisionEncoder` 接入 `Decoder`；
  - 了解非自回归扩散/流匹配模型 **FLUX** 如何复用 TorchTitan 的训练框架底座。

---

## 2. TitanRL 系统架构概览

```mermaid
flowchart LR
    CTRL["RL Controller\n(torchtitan/rl/controller)\n协调全局步调与异步流水"]
    GEN["vLLM Generators\n(torchtitan/rl/generator)\n复用 TorchTitan 模型定义生成 Rollout"]
    VER["Rollout & Verifiers\n(torchtitan/rl/rollout)\n计算 Reward / 优势函数"]
    TRN["RL Trainer\n(torchtitan/rl/trainer)\n复用 TrainingEngine 做 GRPO/DAPO 更新"]
    TRANS["Weight Transport\n(torchtitan/rl/transport)\n将更新后的权重同步给 Generator"]

    CTRL --> GEN
    GEN -->|"Generated Sequences + Logprobs"| VER
    VER -->|"Batches + Rewards"| TRN
    TRN -->|"Updated Weights"| TRANS
    TRANS --> GEN
```

---

## 3. 核心源码精读路径（按兴趣选读）

1. **SFT 与 LoRA**：
   - [torchtitan/models/common/lora.py](../torchtitan/models/common/lora.py) & [torchtitan/config/transform/lora.py](../torchtitan/config/transform/lora.py) — 看 LoRA 怎么作为标准 Transform 注入任意模型。
   - [torchtitan_recipes/sft/slake.py](../torchtitan_recipes/sft/slake.py) — 看一个完整的 SFT Recipe 怎么配置 `ChatProcessor` 和数据集。
2. **TitanRL**：
   - [torchtitan/rl/README.md](../torchtitan/rl/README.md) — TitanRL 架构与设计动机总览。
   - [torchtitan/rl/BITWISE_PARITY.md](../torchtitan/rl/BITWISE_PARITY.md) & [torchtitan/distributed/batch_invariant.py](../torchtitan/distributed/batch_invariant.py) — 极推荐一读！理解为什么普通 GPU 算子在不同 Batch Size 下浮点累加顺序不同会破坏 RL 数值一致性，以及 batch-invariant mode 的原理。
   - [torchtitan_recipes/rl/dapo_math.py](../torchtitan_recipes/rl/dapo_math.py) — 看一个真实数学推理 RL 实验的配置结构。
3. **多模态（VLM 与 FLUX）**：
   - [torchtitan/models/common/vision_encoder.py](../torchtitan/models/common/vision_encoder.py) & [torchtitan/models/common/multimodal.py](../torchtitan/models/common/multimodal.py) — 视觉编码器如何与文本 Decoder 融合。
   - [torchtitan/models/flux/](../torchtitan/models/flux/) & [torchtitan_recipes/models/flux.py](../torchtitan_recipes/models/flux.py) — 看看文生图模型如何挂入同一套 `Trainer` 骨架。

---

## 4. 轻量探索实验（可选）

### 实验 10.1：查看 FLUX 与 SFT 的解析配置，对比它们与纯文本预训练的异同
```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
# 1. 查看 FLUX debug 配置
python -m torchtitan.train \
  --module torchtitan_recipes.tests.models.flux \
  --config flux_debugmodel \
  --print-config | head -n 60

# 2. 如果后续要实际跑 RL / VLM / FLUX 训练，可按需在 /opt/tt_env 中补装对应可选依赖：
# uv pip install --python /opt/tt_env/venv/bin/python -r .ci/docker/requirements-vlm.txt
# uv pip install --python /opt/tt_env/venv/bin/python -r .ci/docker/requirements-flux.txt
# uv pip install --python /opt/tt_env/venv/bin/python -r .ci/docker/requirements-rl.txt
```

---

## 5. 验收思考题

1. 为什么业界很多 RL 框架（把一套训练代码和另一套独立写的 vLLM/SGLang 推理代码硬拼在一起）经常出现“训着训着崩掉”且极难排查？TitanRL 的 **Unified Model Definition + Batch-Invariant Mode** 分别解决了哪一层问题？
2. 在 RL 异步流水线里，Generator 正在用版本 $t$ 的权重生成样本，同时 Trainer 正在更新到版本 $t+1$，这里的 **Weight Transport** 为什么是重要瓶颈，应该怎么设计以减少空闲等待？
3. 回顾整个 TorchTitan 架构（第 00～10 章）：如果明天让你从零为一个新团队选型或设计大模型训练框架，你会最优先借鉴 TorchTitan 的哪 3 个设计？

---

## 6. 个人笔记区

> （记录你的全栈架构复盘与最终学习总结！）
