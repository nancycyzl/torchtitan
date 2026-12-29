# 02 配置系统：`Configurable`、Python Recipe、Transform 与 `@override`

> **定位**：理解大型训练框架最容易失控的复杂度来源——**配置爆炸**。TorchTitan 放弃了传统的海量 CLI Flag 和深层嵌套 YAML，转而用一套“类型安全的 Python Recipe + 声明式 Transform + 无侵入 `@override`”体系来管理实验。

---

## 1. 学习目标

- 理解 `Configurable` 与嵌套 `Config` dataclass 模式（`config.build()` 工厂机制）。
- 掌握 `ConfigLoader` 如何从 `--module` + `--config` 加载 Python 函数并构建配置树。
- 理解 `config/transform/` 的设计：如何在不修改模型代码的前提下，用可组合的 Transform（如 LoRA、量化、Async TP、Dist-MoE）批量改写配置树。
- 掌握 `@override`（[OVERRIDE.md](../torchtitan/config/OVERRIDE.md)）：如何通过 `--override module.fn` 在不改仓库一行代码的情况下替换任意层/算子实现（如接入自定义 fused kernel）。

---

## 2. 架构流程图

```mermaid
flowchart LR
    R["Python Recipe 函数\n(torchtitan_recipes/models/llama3.py)"] -->|"返回 Trainer.Config 树"| TF["apply_transforms()\n静态配置变换\n(LoRA / MXFP8 / AsyncTP / DistMoE)"]
    TF --> OVR["@override 注册与匹配\n(--override pkg.mod.fn={kwargs})\n按 Config 类型 + FQN glob 替换节点"]
    OVR --> VAL["配置校验\n(config/validation.py)"]
    VAL --> BUILD["config.build()\n递归实例化所有 Configurable 对象"]
```

---

## 3. 核心源码精读路径（按顺序读）

1. **[torchtitan/config/README.md](../torchtitan/config/README.md)** — 官方配置设计理念必读。
2. **[torchtitan/config/configurable.py](../torchtitan/config/configurable.py)** — 精读 `Configurable` 基类与 `Config.build()` 协议（全仓库几乎所有组件都继承它）。
3. **[torchtitan/config/loader.py](../torchtitan/config/loader.py)** & **[torchtitan/config/configs.py](../torchtitan/config/configs.py)** — 看清 `ConfigLoader` 的 CLI 参数、`TrainingConfig`、`PrecisionConfig`、`CommConfig`、`DebugConfig`。
4. **[torchtitan/config/parallelism.py](../torchtitan/config/parallelism.py)** — 所有 N-D 并行度配置都在这里定义和校验。
5. **[torchtitan/config/transform/README.md](../torchtitan/config/transform/README.md)** & **[torchtitan/config/transform/apply.py](../torchtitan/config/transform/apply.py)** — 看看 `apply_transforms` 如何遍历 dataclass 配置树并应用 `LoRATransform`、`QuantizationTransform`、`AsyncTensorParallelTransform`。
6. **[torchtitan/config/OVERRIDE.md](../torchtitan/config/OVERRIDE.md)** & **[torchtitan/config/override.py](../torchtitan/config/override.py)** — 精读 `@override` 装饰器、FQN glob 匹配和冲突检测。
7. **实战对照**：
   - [torchtitan_recipes/models/llama3.py](../torchtitan_recipes/models/llama3.py)（看一个生产级 `llama3_8b` Recipe 长什么样）
   - [torchtitan_recipes/overrides/fused_swiglu.py](../torchtitan_recipes/overrides/fused_swiglu.py)（看一个真实 `@override` 怎么替换 SwiGLU 层）

---

## 4. Colab 单卡动手实验

### 实验 2.1：编写一个自定义 Recipe 并对比 `--print-config` 差异
在 `/tmp/my_ch02_recipe.py` 中基于 `llama3_debugmodel` 派生一个开启 LoRA 的配置，并用 `diff` 观察 `apply_transforms` 对配置树做的精确改写：

```bash
source /opt/tt_env/venv/bin/activate && cd /content/torchtitan
cat << 'EOF' > /tmp/my_ch02_recipe.py
from torchtitan.config.transform import apply_transforms, LoRATransform
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

def llama3_debug_base():
    return llama3_debugmodel()

def llama3_debug_lora():
    cfg = llama3_debugmodel()
    apply_transforms(cfg, [LoRATransform(rank=8, alpha=16.0)])
    return cfg
EOF

PYTHONPATH=/tmp python -m torchtitan.train --module my_ch02_recipe --config llama3_debug_base --print-config > /tmp/base_cfg.txt
PYTHONPATH=/tmp python -m torchtitan.train --module my_ch02_recipe --config llama3_debug_lora --print-config > /tmp/lora_cfg.txt
diff -u /tmp/base_cfg.txt /tmp/lora_cfg.txt | head -n 60
```

**观察重点**：`LoRATransform` 把模型里哪些 `Linear.Config` 替换成了 `LoRALinear.Config`，又是如何自动冻结非 LoRA 参数的？

### 实验 2.2：体验 `--override` 无侵入替换模块
用 `--print-config` 对比加上 `--override torchtitan_recipes.overrides.fused_swiglu.fused_swiglu` 前后配置树的变化：

```bash
python -m torchtitan.train \
  --module torchtitan_recipes.tests.models.llama3 \
  --config llama3_debugmodel \
  --override torchtitan_recipes.overrides.fused_swiglu.fused_swiglu \
  --print-config | grep -i -C 2 "swiglu\|feed_forward" | head -n 40
```

---

## 5. 验收思考题

1. 相比 Megatron-LM 动辄上百个命令行参数（`--tensor-model-parallel-size ...`）或 Hydra/YAML，用 Python 函数做 Recipe 有哪些优势？又会带来哪些需要注意的约束（比如配置序列化与复现）？
2. `Transform` 和 `@override` 都能修改配置树，它们在定位和使用场景上有什么区别？
3. 当两个 `@override` 同时命中配置树里的同一个节点（FQN）时，框架会怎么处理？为什么要这么设计？
4. 如果你要给某个模型仅在第 `0..2` 层换用新的 Attention 实现，其他层保持默认，用 `@override(..., fqns=[...])` 该怎么写？

---

## 6. 个人笔记区

> （记录你的 diff 发现与自己写一个迷你 Recipe / Override 的心得）
