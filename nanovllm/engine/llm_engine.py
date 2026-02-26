import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    """
    LLM 推理引擎的核心编排器

    功能：
    1. 管理多进程张量并行（Tensor Parallelism）
    2. 协调tokenizer、scheduler和model_runner三大组件
    3. 提供统一的generate()接口，类似vLLM的API

    执行流程：
    add_request() → tokenize → Sequence → Scheduler.add()
      → 循环: schedule() → run() → postprocess()
      → 直到所有请求完成 → decode() → 返回结果
    """
    def __init__(self, model, **kwargs):
        """
        初始化LLM引擎

        参数:
            model: 模型路径或HuggingFace模型名称
            **kwargs: 配置参数（会过滤出Config类的有效字段）

        多进程张量并行设置：
        - Rank 0（主进程）：运行scheduler和tokenizer，协调整体流程
        - Rank 1-N（子进程）：纯模型推理worker，通过SharedMemory+NCCL通信
        - 使用spawn上下文确保CUDA初始化正确
        """
        # 从kwargs中提取Config类的有效参数
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # 启动tensor_parallel_size-1个worker进程（rank 1到N）
        self.ps = []  # 子进程列表
        self.events = []  # 用于进程间同步的事件对象
        ctx = mp.get_context("spawn")  # spawn模式避免CUDA fork问题
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 主进程作为rank 0的ModelRunner
        self.model_runner = ModelRunner(config, 0, self.events)

        # 初始化tokenizer和scheduler
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)

        # 注册退出时的清理函数
        atexit.register(self.exit)

    def exit(self):
        """
        清理资源并关闭所有worker进程

        调用顺序：
        1. 通知所有worker进程退出
        2. 删除主进程的model_runner（释放GPU显存）
        3. 等待所有子进程结束
        """
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加一个生成请求到调度器

        参数:
            prompt: 输入提示（字符串或token ID列表）
            sampling_params: 采样参数（temperature、top_p、max_tokens等）

        流程:
        1. 如果是字符串，先用tokenizer编码成token IDs
        2. 创建Sequence对象（包含prompt tokens和采样参数）
        3. 加入scheduler的等待队列
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        """
        执行一次推理步骤（主循环的核心）

        流程:
        1. Scheduler调度：从等待队列选择sequences进行prefill或decode
        2. ModelRunner执行：运行模型前向传播，生成新token
        3. Scheduler后处理：更新sequence状态，处理完成的请求

        返回:
            outputs: 已完成的sequences列表 [(seq_id, token_ids), ...]
            num_tokens: 本次处理的token数量
                - 正数：prefill阶段处理的总token数
                - 负数：decode阶段的sequence数量（用负数区分）
        """
        # 调度：选择要处理的sequences和执行模式（prefill/decode）
        seqs, is_prefill = self.scheduler.schedule()

        # 执行模型推理：返回每个sequence生成的新token ID
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 后处理：更新sequence状态、检查是否完成、管理KV cache
        self.scheduler.postprocess(seqs, token_ids)

        # 收集已完成的sequences
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]

        # 计算吞吐量统计用的token数（prefill为正，decode为负）
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def is_finished(self):
        """
        检查是否所有请求都已完成

        返回:
            bool: True表示没有等待或运行中的请求
        """
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        批量生成文本（主要的公开API接口）

        参数:
            prompts: 输入提示列表（字符串或token ID列表）
            sampling_params: 采样参数（可以是单个参数应用到所有prompts，或每个prompt一个）
            use_tqdm: 是否显示进度条和吞吐量统计

        返回:
            list[dict]: 生成结果列表，每个元素包含:
                - "text": 解码后的文本
                - "token_ids": 生成的token ID列表

        执行流程:
        1. 将所有prompts加入调度器的等待队列
        2. 循环执行step()直到所有请求完成
        3. 收集结果并按原始顺序返回
        4. 实时统计prefill和decode阶段的吞吐量
        """
        # 初始化进度条
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)

        # 统一sampling_params格式：如果是单个参数，复制给所有prompts
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        # 将所有请求加入调度器
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # 用于收集完成的结果（key=seq_id, value=token_ids）
        outputs = {}
        prefill_throughput = decode_throughput = 0.

        # 主循环：持续执行step直到所有请求完成
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()

            # 更新吞吐量统计
            if use_tqdm:
                if num_tokens > 0:
                    # Prefill阶段：计算处理的总token数/秒
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    # Decode阶段：计算生成的sequence数/秒
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })

            # 收集本次step完成的sequences
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)  # 每完成一个请求，进度条+1

        # 按seq_id排序，确保输出顺序与输入顺序一致
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]

        # 解码token IDs为文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]

        if use_tqdm:
            pbar.close()
        return outputs
