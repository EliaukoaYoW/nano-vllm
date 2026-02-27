# Nano-vLLM 小白手册

> 一个从零实现的轻量级 LLM 推理引擎，约 1200 行 Python 代码，性能媲美甚至超越 vLLM。

---
## 一、这个项目是干什么的？

你可能用过 ChatGPT、通义千问这类大语言模型（LLM）。当你输入一句话，模型会一个 token 一个 token 地"吐"出回答。

**推理引擎**就是负责高效执行这个"吐 token"过程的系统。[vLLM](https://github.com/vllm-project/vllm) 是业界最流行的开源推理引擎，但代码量巨大（10 万行+）。

**Nano-vLLM** 用 ~1200 行代码复刻了 vLLM 的核心机制，包括：
- PagedAttention（分页 KV 缓存）
- Prefix Caching（前缀缓存复用）
- Continuous Batching（连续批处理）
- Tensor Parallelism（张量并行，多卡推理）
- CUDA Graph（GPU 计算图加速）

目前支持 **Qwen3** 模型。

---


## 二、项目结构总览

```
nano-vllm/
├── example.py                 # 使用示例：怎么调用这个引擎
├── bench.py                   # 性能基准测试
├── pyproject.toml             # 项目元信息和依赖
│
└── nanovllm/                  # 核心代码
    ├── __init__.py            # 导出 LLM 和 SamplingParams
    ├── llm.py                 # LLM 类（用户入口，继承自 LLMEngine）
    ├── config.py              # 配置参数
    ├── sampling_params.py     # 采样参数（温度、最大 token 数等）
    │
    ├── engine/                # 引擎核心（调度 + 执行）
    │   ├── llm_engine.py      # 引擎主类：串联 tokenizer、scheduler、model_runner
    │   ├── scheduler.py       # 调度器：决定哪些请求该 prefill、哪些该 decode
    │   ├── block_manager.py   # 内存管理：KV 缓存的分配、释放、前缀复用
    │   ├── sequence.py        # 序列状态：跟踪每个请求的 token、状态、block 映射
    │   └── model_runner.py    # 模型执行器：准备输入张量、跑模型、CUDA Graph
    │
    ├── models/                # 模型实现
    │   └── qwen3.py           # Qwen3 完整实现（Attention + MLP + Decoder Layer）
    │
    ├── layers/                # 基础算子层
    │   ├── attention.py       # Flash Attention + KV Cache 存储（含 Triton kernel）
    │   ├── linear.py          # 线性层（支持张量并行的多种变体）
    │   ├── rotary_embedding.py# RoPE 旋转位置编码
    │   ├── layernorm.py       # RMSNorm（含残差融合优化）
    │   ├── embed_head.py      # 词嵌入 + LM Head（支持词表并行）
    │   ├── sampler.py         # Token 采样（Gumbel-max 技巧）
    │   └── activation.py      # SiLU 激活函数
    │
    └── utils/
        ├── loader.py          # 模型权重加载（从 safetensors 文件）
        └── context.py         # 全局执行上下文（prefill/decode 模式切换）
```

---


## 三、核心概念速查

### 3.1 Prefill vs Decode

LLM 推理分两个阶段：

| 阶段 | 做什么 | 特点 |
|------|--------|------|
| **Prefill**（预填充） | 一次性处理用户输入的所有 prompt token | 计算密集，吞吐高 |
| **Decode**（解码） | 每次只生成 1 个新 token，自回归循环 | 访存密集，延迟敏感 |

```
用户输入: "你好，请介绍一下自己"
         ↓ Prefill（一次处理全部 prompt）
模型内部状态就绪
         ↓ Decode（逐个生成）
"我" → "是" → "一个" → "AI" → "助手" → ...
```

### 3.2 KV Cache（键值缓存）

Transformer 的 Attention 层在每一步都需要用到之前所有 token 的 Key 和 Value。如果每次都重新算，太浪费了。

**KV Cache** = 把算过的 K、V 存起来，下次直接查表。

Nano-vLLM 把 KV Cache 切成固定大小的 **Block**（默认 256 token 一块），像操作系统管理内存页一样管理它们。

### 3.3 Prefix Caching（前缀缓存）

如果多个请求有相同的 prompt 前缀（比如都用同一个 system prompt），它们的 KV Cache 是一样的。

Nano-vLLM 用 **xxhash** 对 token 序列做哈希，相同前缀直接复用已有的 KV Cache block，避免重复计算。

### 3.4 Continuous Batching（连续批处理）

传统方式：一批请求必须全部完成才能处理下一批。
连续批处理：某个请求完成后立刻腾出位置给新请求，GPU 利用率更高。

### 3.5 Tensor Parallelism（张量并行）

把模型的权重矩阵切分到多张 GPU 上，每张卡算一部分，最后汇总。适合单个模型太大放不下一张卡的场景。

### 3.6 CUDA Graph

GPU 执行小 kernel 时，CPU 调度开销占比很大。CUDA Graph 把一系列 GPU 操作"录制"下来，之后一键"回放"，省去反复调度的开销。Decode 阶段每次只处理 1 个 token，kernel 很小，CUDA Graph 加速效果显著。

---

## 四、一次推理请求的完整生命周期

下面用一张流程图展示从用户调用到拿到结果的全过程：

```
用户调用 llm.generate(["你好"], SamplingParams(temperature=0.6, max_tokens=256))
│
├─ 1. Tokenize: "你好" → [108386, 104169]  (token_ids)
│
├─ 2. 创建 Sequence 对象，加入 Scheduler 的 waiting 队列
│
├─ 3. Scheduler.schedule() → 发现 waiting 队列有请求
│   ├─ BlockManager 分配 KV Cache blocks
│   ├─ 检查前缀缓存命中情况
│   └─ 返回 (seqs, is_prefill=True)
│
├─ 4. ModelRunner.run(seqs, is_prefill=True)
│   ├─ prepare_prefill(): 拼接所有序列的 input_ids、positions、slot_mapping
│   ├─ 设置全局 Context（prefill 模式）
│   ├─ model.forward(): Embedding → N × DecoderLayer → RMSNorm
│   │   └─ 每层: RMSNorm → Attention(Q,K,V + RoPE + Flash Attention + 写入 KV Cache) → RMSNorm → MLP(Gate+Up → SiLU → Down)
│   ├─ compute_logits(): 取每个序列最后一个位置的 hidden_state → LM Head → logits
│   └─ Sampler: logits / temperature → softmax → Gumbel-max 采样 → token_id
│
├─ 5. Scheduler.postprocess(): 把新 token 追加到 Sequence
│   ├─ 检查是否遇到 EOS 或达到 max_tokens
│   └─ 未结束 → 序列留在 running 队列
│
├─ 6. 循环: Scheduler.schedule() → 这次返回 (seqs, is_prefill=False)
│   ├─ ModelRunner.run(seqs, is_prefill=False)  ← Decode 阶段
│   │   ├─ prepare_decode(): 每个序列只取最后一个 token
│   │   ├─ 如果启用 CUDA Graph → 回放预录制的计算图
│   │   └─ 采样得到下一个 token
│   └─ postprocess() → 追加 token，检查终止条件
│
├─ 7. 重复步骤 6，直到所有序列完成
│
└─ 8. Tokenizer.decode(token_ids) → 返回文本结果
```

---


## 五、逐文件代码导读

### 5.1 入口层

#### `nanovllm/llm.py` — 用户接口
```python
class LLM(LLMEngine):
    pass
```
就这一行。`LLM` 只是 `LLMEngine` 的别名，保持和 vLLM 一致的 API 风格。

#### `nanovllm/sampling_params.py` — 采样参数
```python
@dataclass
class SamplingParams:
    temperature: float = 1.0    # 温度越高，输出越随机
    max_tokens: int = 64        # 最多生成多少个 token
    ignore_eos: bool = False    # 是否忽略结束符（benchmark 用）
```
注意：不允许 temperature ≈ 0（贪心解码），因为采样逻辑用的是 Gumbel-max 技巧，温度为 0 会除零。

#### `nanovllm/config.py` — 全局配置
关键参数：
- `max_num_batched_tokens = 16384`：一个 batch 最多处理多少 token
- `max_num_seqs = 512`：同时处理的最大序列数
- `gpu_memory_utilization = 0.9`：GPU 显存使用比例
- `kvcache_block_size = 256`：每个 KV Cache block 的 token 数
- `enforce_eager = False`：设为 True 则禁用 CUDA Graph

### 5.2 引擎层（engine/）

#### `sequence.py` — 序列状态管理

每个推理请求对应一个 `Sequence` 对象：

```python
class Sequence:
    seq_id          # 唯一 ID
    status          # WAITING → RUNNING → FINISHED
    token_ids       # prompt + 已生成的 token
    block_table     # 该序列占用的 KV Cache block ID 列表
    num_cached_tokens  # 前缀缓存命中了多少 token
```

重要属性：
- `num_blocks`：需要多少个 block = ceil(总 token 数 / block_size)
- `last_block_num_tokens`：最后一个 block 里实际有多少 token
- `completion_token_ids`：只返回生成的部分（不含 prompt）

序列还实现了 `__getstate__` / `__setstate__`，用于多进程间通过共享内存传递时的序列化优化——decode 阶段只传最后一个 token 而非整个序列。

#### `scheduler.py` — 调度器

调度器维护两个队列：
- `waiting`：等待 prefill 的新请求
- `running`：正在 decode 的请求

`schedule()` 的逻辑：
```
1. 优先处理 waiting 队列（prefill 优先）
   - 逐个取出，检查 block 是否够分配
   - 够 → 分配 block，移入 running
   - 不够 → 停止，等下一轮
   - 只要有任何 prefill，就返回 is_prefill=True

2. 如果 waiting 为空，处理 running 队列（decode）
   - 逐个检查是否能追加新 block
   - 不够 → 抢占（preempt）：把最后加入的序列踢回 waiting，释放其 block
   - 返回 is_prefill=False
```

`postprocess()`：把模型输出的 token 追加到序列，检查是否该结束。

#### `block_manager.py` — KV Cache 内存管理

这是整个项目最精巧的部分之一。

核心思想：把 KV Cache 显存切成固定大小的 block，用类似操作系统页表的方式管理。

```
Block:
  block_id    → 物理 block 编号
  ref_count   → 引用计数（多个序列可能共享同一个 block）
  hash        → 该 block 对应的 token 序列哈希值
  token_ids   → 该 block 存储的 token 内容
```

前缀缓存流程：
```
序列 A: [system_prompt] + [user_msg_A]
序列 B: [system_prompt] + [user_msg_B]

分配 block 时：
  Block 0: hash([system_prompt 前 256 token]) → 计算并缓存
  序列 B 分配时发现 Block 0 的 hash 匹配 → 直接复用，ref_count++
  → 省去了 system_prompt 部分的重复计算
```

#### `model_runner.py` — 模型执行器

这是连接调度器和模型的桥梁，也是最复杂的文件。

主要职责：
1. **多进程管理**：rank 0 是主进程，rank 1+ 是 worker。通过共享内存（SharedMemory）+ Event 同步通信
2. **输入准备**：
   - `prepare_prefill()`：拼接多个序列的 token，计算 cu_seqlens（累积序列长度，Flash Attention 需要）、slot_mapping（token 写入 KV Cache 的位置）
   - `prepare_decode()`：每个序列只取最后一个 token，准备 block_table 和 context_lens
3. **KV Cache 分配**：根据 GPU 剩余显存动态计算能分配多少 block
4. **CUDA Graph 录制**：对 batch_size = 1, 2, 4, 8, 16, 32, ... 分别录制计算图，推理时选最接近的回放

关键流程 `run()`：
```python
def run(self, seqs, is_prefill):
    input_ids, positions = prepare_prefill(seqs) if is_prefill else prepare_decode(seqs)
    temperatures = prepare_sample(seqs)
    logits = run_model(input_ids, positions, is_prefill)  # 可能走 CUDA Graph
    token_ids = sampler(logits, temperatures)
    return token_ids
```

#### `llm_engine.py` — 引擎主类

把所有组件串起来：

```python
class LLMEngine:
    def __init__(self, model, **kwargs):
        # 1. 创建配置
        # 2. 启动 worker 进程（张量并行时）
        # 3. 创建 ModelRunner（加载模型、分配 KV Cache、录制 CUDA Graph）
        # 4. 创建 Tokenizer
        # 5. 创建 Scheduler

    def generate(self, prompts, sampling_params):
        # 1. 对每个 prompt 调用 add_request()（tokenize + 加入调度队列）
        # 2. 循环调用 step() 直到所有序列完成
        # 3. step() = schedule() → model_runner.run() → postprocess()
        # 4. decode token_ids → 返回文本
```

### 5.3 模型层（models/）

#### `qwen3.py` — Qwen3 模型实现

标准 Transformer Decoder 结构：

```
输入 token_ids
    ↓
VocabParallelEmbedding（词嵌入，支持词表并行）
    ↓
× N 层 Qwen3DecoderLayer:
    ├─ RMSNorm（带残差融合）
    ├─ Qwen3Attention:
    │   ├─ QKV 投影（QKVParallelLinear，一次算出 Q/K/V）
    │   ├─ Q/K Norm（Qwen3 特有，无 bias 时启用）
    │   ├─ RoPE 旋转位置编码
    │   ├─ Flash Attention + KV Cache 读写
    │   └─ Output 投影（RowParallelLinear）
    ├─ RMSNorm（带残差融合）
    └─ Qwen3MLP:
        ├─ Gate + Up 投影（MergedColumnParallelLinear）
        ├─ SiLU 激活
        └─ Down 投影（RowParallelLinear）
    ↓
RMSNorm
    ↓
ParallelLMHead → logits
```

`packed_modules_mapping` 是权重加载的映射表：HuggingFace 的权重是 q_proj/k_proj/v_proj 分开存的，但 Nano-vLLM 把它们合并成了一个 qkv_proj，加载时需要做对应的切片拼接。

### 5.4 算子层（layers/）

#### `attention.py` — 注意力 + KV Cache

两个关键操作：
1. **store_kvcache**：用 Triton 自定义 kernel 把当前步的 K、V 写入 KV Cache 的指定 slot
2. **Attention.forward()**：
   - Prefill → `flash_attn_varlen_func`（变长序列的 Flash Attention）
   - Decode → `flash_attn_with_kvcache`（从 KV Cache 读取历史 K/V）
   - 如果有前缀缓存命中 → prefill 时也从 KV Cache 读取（通过 block_table）

#### `linear.py` — 张量并行线性层

```
ReplicatedLinear     → 每张卡存完整权重（不切分）
ColumnParallelLinear → 按输出维度切分（每卡算一部分输出）
MergedColumnParallelLinear → 多个 Column 合并（如 gate_proj + up_proj）
QKVParallelLinear    → Q/K/V 三个投影合并
RowParallelLinear    → 按输入维度切分 + all_reduce 汇总
```

张量并行的核心思想：
- Column Parallel：Y = X × [W₁ | W₂]，每卡算一部分列，结果拼接
- Row Parallel：Y = X × [W₁; W₂]，每卡算一部分行，结果 all_reduce 求和

#### `rotary_embedding.py` — RoPE 位置编码

预计算所有位置的 cos/sin 值缓存起来，推理时按 position 查表，对 Q 和 K 做旋转。用 `@torch.compile` 加速。

#### `layernorm.py` — RMSNorm

两种模式：
- `rms_forward(x)`：标准 RMSNorm
- `add_rms_forward(x, residual)`：先做残差加法再 Norm，融合操作减少显存读写

#### `sampler.py` — Token 采样

```python
logits / temperature → softmax → Gumbel-max trick
```
Gumbel-max 技巧：`argmax(log(softmax(x)) + Gumbel噪声)` 等价于按概率采样，但可以用 argmax 实现，对 GPU 更友好。代码里用 `probs / exponential(1)` 实现等价效果。

#### `embed_head.py` — 词嵌入和 LM Head

- `VocabParallelEmbedding`：词表按 GPU 数量切分，每卡只存一部分词向量
- `ParallelLMHead`：继承自 Embedding，prefill 时只取每个序列最后一个位置的 hidden_state 做预测（因为只需要预测下一个 token）

### 5.5 工具层（utils/）

#### `context.py` — 全局执行上下文

一个全局 dataclass，存储当前推理步骤的元信息：
- `is_prefill`：当前是 prefill 还是 decode
- `cu_seqlens_q/k`：累积序列长度（Flash Attention 需要）
- `slot_mapping`：token 在 KV Cache 中的物理位置
- `block_tables`：每个序列的 block 映射表

Attention 层和 LM Head 通过 `get_context()` 读取这些信息，避免层层传参。

#### `loader.py` — 权重加载

从 safetensors 文件加载权重，处理 packed_modules_mapping 的拆分逻辑。比如 HuggingFace 存的是 `q_proj.weight`，需要加载到 `qkv_proj.weight` 的对应切片中。

---

## 六、安装上手

### 6.1 安装

```bash
# 预下载 uv 
curl -LsSf https://astral.sh/uv/install.sh | sh

# 克隆项目
git clone https://github.com/ds/nano-vllm.git

# 安装依赖
uv sync
```

### 6.2 下载模型

```bash
# 镜像加速
export HF_ENDPOINT=https://hf-mirror.com

# 手动下载模型权重
hf download Qwen/Qwen3-0.6B --local-dir ~/huggingface/Qwen3-0.6B/
```

### 6.3 运行示例

```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```
### 6.4 关键参数调优

| 参数 | 说明 | 建议 |
|------|------|------|
| `enforce_eager=True` | 禁用 CUDA Graph | 调试时用 True，跑性能用 False |
| `tensor_parallel_size` | GPU 数量 | 单卡设 1 |
| `gpu_memory_utilization` | 显存占用比 | 默认 0.9，OOM 时调低 |
| `max_model_len` | 最大序列长度 | 按需设置，影响 KV Cache 大小 |
| `temperature` | 采样温度 | 0.6 较稳定，1.0 更随机 |

---

## 七、推荐阅读顺序

如果你想深入理解代码，建议按以下顺序阅读：

```
1. example.py              → 了解怎么用
2. sampling_params.py      → 最简单的文件，热身
3. config.py               → 了解有哪些配置项
4. sequence.py             → 理解序列状态管理
5. llm_engine.py           → 理解整体流程
6. scheduler.py            → 理解调度逻辑（prefill 优先、抢占机制）
7. block_manager.py        → 理解 KV Cache 内存管理和前缀缓存
8. context.py              → 理解全局上下文传递
9. model_runner.py         → 理解输入准备、CUDA Graph、多进程通信
10. qwen3.py               → 理解模型结构
11. attention.py            → 理解 Flash Attention 和 KV Cache 读写
12. linear.py              → 理解张量并行
13. loader.py              → 理解权重加载和 packed modules 映射
```

---

## 八、常见问题

**Q: 为什么不支持贪心解码（temperature=0）？**
A: Sampler 用的是 Gumbel-max 技巧，需要除以 temperature，为 0 会出错。如果需要近似贪心，可以设一个很小的值如 0.01。

**Q: 为什么 block_size 默认 256 这么大？**
A: 更大的 block 意味着更少的 block 数量，管理开销更小，前缀缓存的哈希计算也更少。但也意味着最后一个 block 可能浪费更多空间。256 是在效率和浪费之间的权衡。

**Q: CUDA Graph 为什么只对 decode 有效？**
A: Prefill 阶段每个 batch 的序列长度不同，输入 shape 变化大，无法预录制。Decode 阶段每个序列只处理 1 个 token，batch_size 相对固定，适合录制。

**Q: 多卡通信用的什么？**
A: NCCL（`dist.init_process_group("nccl")`），这是 NVIDIA GPU 间通信的标准库。主进程和 worker 之间的控制信息通过 SharedMemory + Event 传递，模型计算的同步通过 NCCL 的 all_reduce / gather 完成。

**Q: 怎么添加新模型支持？**
A: 参考 `qwen3.py`，实现对应的 Attention/MLP/DecoderLayer/Model/ForCausalLM 类，确保 `packed_modules_mapping` 正确映射权重名称，然后在 `model_runner.py` 中替换模型类即可。
