"""
core/llm_client.py —— 本地 LLM 客户端（支持 transformers / vLLM 双后端）
=========================================================================

本模块封装了与本地 Qwen 模型的交互接口。
所有上层模块（feature_engineer、predictor 等）只需调用
  client.chat(用户消息)  →  返回字符串
  client.chat_json(用户消息)  →  返回解析好的 dict/list
无需关心底层用的是哪种推理方式。

【两种后端说明】
─────────────────────────────────────────────────────────────────
后端              | 原理                      | 适用场景
─────────────────────────────────────────────────────────────────
transformers      | 直接把模型权重加载进 GPU   | 单机单任务，开箱即用
                  | 用 HuggingFace generate()  | 无需额外服务进程
─────────────────────────────────────────────────────────────────
vllm              | 启动一个 HTTP 服务          | 高并发、多进程复用模型
                  | 用 OpenAI 兼容 API 通信     | 比 transformers 快 3-5x
─────────────────────────────────────────────────────────────────

【依赖安装】
  # transformers 后端（必须）
  pip install transformers torch accelerate

  # vllm 后端（可选，需要额外安装）
  pip install vllm
  # 启动 vLLM 服务（另开一个终端）
  python -m vllm.entrypoints.openai.api_server \\
      --model Qwen/Qwen2.5-7B-Instruct \\
      --dtype auto --port 8000
"""

from __future__ import annotations

import json
import re
from typing import Optional


# ============================================================
# 工厂函数：根据配置创建对应的客户端
# ============================================================

def create_client(llm_config: dict) -> "LocalLLMClient":
    """
    根据 config.yaml 中 llm 段落的配置，创建并返回正确的客户端。

    参数
    ----
    llm_config : config.yaml 中 llm: 段落对应的字典。

    返回
    ----
    LocalLLMClient 实例（已完成模型加载或服务连接）。
    """
    backend = llm_config.get("backend", "transformers")
    return LocalLLMClient(llm_config)


def _strip_thinking(text: str) -> str:
    """剥离 Qwen3/3.5 思考过程，兼容两种输出格式。

    格式A — 模型自行生成完整标签对（某些部署）：
        <think>推理内容</think>答案

    格式B — chat template 已将 <think> 预置到 prompt 末尾，
             模型输出只含推理内容和闭合标签：
        推理内容</think>答案

    两种格式均取第一个 </think> 之后的内容作为最终答案。
    若文本中没有任何 </think>，原样返回（未开启 thinking 时的正常情况）。
    """
    # 格式A：先剥除完整 <think>...</think> 对（支持连续多个）
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()

    # 格式B：若仍存在 </think>，取第一个闭合标签之后的内容
    if "</think>" in text:
        text = text[text.find("</think>") + len("</think>"):].strip()

    return text


def _extract_json_from_text(text: str) -> dict | list:
    """从模型回复中提取最可能的顶层 JSON 对象或数组。"""
    decoder = json.JSONDecoder()

    # 1）直接解析，只允许首尾空白。
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2）如果存在 Markdown 围栏代码块，优先解析代码块。
    for code_block in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I):
        block = code_block.group(1).strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3）从每个可能的 JSON 起始符尝试解码。选择结束位置最靠后的候选，
    # 这样可以优先使用最终答案，避开思考过程里出现的 JSON 片段。
    best: tuple[int, int, dict | list] | None = None
    for match in re.finditer(r"[\{\[]", text):
        start = match.start()
        try:
            parsed, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, (dict, list)):
            continue
        end = start + consumed
        candidate = (end, -start, parsed)
        if best is None or candidate[:2] > best[:2]:
            best = candidate

    if best is not None:
        return best[2]

    raise json.JSONDecodeError("未找到 JSON 对象或数组", text, 0)


# ============================================================
# 统一客户端类
# ============================================================

class LocalLLMClient:
    """
    本地 LLM 统一接口，内部根据 backend 配置选择推理方式。

    使用示例：
        client = LocalLLMClient(cfg["llm"])
        reply = client.chat("请分析这个特征对预测目标的影响")
        data  = client.chat_json("请以 JSON 格式返回特征列表")
    """

    def __init__(self, config: dict):
        """
        初始化客户端，根据 backend 字段选择加载策略。

        参数
        ----
        config : config.yaml 中 llm: 段落的字典，需包含 backend、
                 model_name_or_path 等字段。
        """
        self.backend: str = config.get("backend", "transformers")
        self.max_new_tokens: int = config.get("max_new_tokens", 2048)
        self.temperature: float = config.get("temperature", 0.0)

        if self.backend == "transformers":
            self._init_transformers(config)
        elif self.backend == "vllm":
            self._init_vllm(config)
        else:
            raise ValueError(
                f"不支持的 backend: '{self.backend}'。"
                f"请在 config.yaml 中将 llm.backend 设为 'transformers' 或 'vllm'。"
            )

    # ----------------------------------------------------------
    # 后端 A：HuggingFace transformers（直接加载到 GPU）
    # ----------------------------------------------------------

    def _init_transformers(self, config: dict) -> None:
        """
        使用 transformers 库将 Qwen 模型加载到本地 GPU。

        首次运行时如果填写的是 HuggingFace 模型 ID（如 Qwen/Qwen2.5-7B-Instruct），
        会自动从 HuggingFace Hub 下载权重（约几 GB，需要网络）。
        下载完成后会缓存在 ~/.cache/huggingface/，之后直接读缓存。

        如果服务器无法访问 HuggingFace，可以：
          1. 提前下载到本地，model_name_or_path 填本地路径
          2. 设置环境变量 HF_ENDPOINT=https://hf-mirror.com 使用镜像
        """
        # 延迟导入：只有用到 transformers 后端时才需要安装这些库
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "缺少必要依赖！请运行：pip install transformers torch accelerate"
            )

        model_path: str = config["model_name_or_path"]
        dtype_str: str = config.get("torch_dtype", "auto")
        device: str = config.get("device", "auto")

        # 将配置字符串转换为 torch dtype 对象
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",  # transformers 会自动选择（通常是 bfloat16）
        }
        torch_dtype = dtype_map.get(dtype_str, "auto")

        print(f"[LLM] 正在加载模型：{model_path}")
        print(f"      设备={device}  数据类型={dtype_str}")

        # 加载 tokenizer（负责文字 ↔ token ID 的转换）
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,  # Qwen 有自定义代码，需要信任
        )

        # device_map="auto" 在无 GPU 时会把部分层放到 meta 设备，
        # 导致 generate() 内部调用 tensor.item() 时报
        # "RuntimeError: Tensor.item() cannot be called on meta tensors"。
        # 检测到 PyTorch CUDA 不可用时回退到 device_map=None，将模型完整加载到 CPU。
        torch_has_gpu = torch.cuda.is_available()

        # 若 torch 报告无 GPU，尝试用 cupy 二次确认系统是否确实有 CUDA 设备。
        # cuML 和 cupy 使用自带 CUDA runtime，torch 需要独立编译的 CUDA 版本。
        if not torch_has_gpu:
            try:
                import cupy  # noqa: PLC0415
                _cupy_gpu = cupy.cuda.is_available()
            except (ImportError, Exception):
                _cupy_gpu = False

            if _cupy_gpu:
                print(
                    "      [警告] 系统 GPU 可用（cuML 正常），但 PyTorch 为 CPU-only 版本。\n"
                    "      LLM 推理将在 CPU 上运行（速度慢）。\n"
                    "      如需 GPU 推理，请安装 CUDA 版 PyTorch，例如：\n"
                    "        pip install torch --index-url https://download.pytorch.org/whl/cu121"
                )
            else:
                print("      （PyTorch CUDA 不可用，LLM 将在 CPU 运行）")

        if device == "auto" and not torch_has_gpu:
            resolved_device_map = None   # 不使用 dispatch，直接加载到 CPU
            fallback_device = "cpu"
        else:
            resolved_device_map = device
            fallback_device = None

        # 加载模型权重（有 GPU 时 device_map="auto" 自动多卡均衡）
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=resolved_device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

        # CPU 回退时手动移到 CPU（from_pretrained 默认也在 CPU，保险起见显式指定）
        if fallback_device is not None:
            self._model = self._model.to(fallback_device)

        self._model.eval()  # 切换到推理模式，关闭 dropout 等训练特有层

        print(f"[LLM] 模型加载完成 ✓")
        self._print_gpu_usage()

    def _init_vllm(self, config: dict) -> None:
        """
        连接到本地已经启动的 vLLM 服务器。
        vLLM 提供 OpenAI 兼容的 HTTP API，这里用 openai 库来调用。

        使用前需要先在另一个终端启动 vLLM 服务：
          python -m vllm.entrypoints.openai.api_server \\
              --model Qwen/Qwen2.5-7B-Instruct --port 8000

        vLLM 的优势：
          - 支持 PagedAttention，显存利用率更高
          - 支持并发请求（多个进程同时调用同一个模型服务）
          - 推理速度比 transformers 快 3-5 倍
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "vllm 后端需要 openai 库！请运行：pip install openai"
            )

        base_url: str = config.get("vllm_base_url", "http://localhost:8000/v1")
        self._model_name: str = config["model_name_or_path"]

        # vLLM 使用 OpenAI 兼容 API，api_key 填任意非空字符串即可
        self._vllm_client = OpenAI(api_key="EMPTY", base_url=base_url)

        print(f"[LLM] 已连接 vLLM 服务：{base_url}")
        print(f"      使用模型：{self._model_name}")

    # ----------------------------------------------------------
    # 对外公共接口
    # ----------------------------------------------------------

    def chat(
        self,
        user_message: str,
        system_message: str = "",
        enable_thinking: bool = False,
    ) -> str:
        """
        向模型发送一条消息，返回模型的回复文本。

        参数
        ----
        user_message    : 你想问模型的问题或给出的指令。
        system_message  : 角色设定（告诉模型它是谁、要做什么）。
        enable_thinking : 是否启用 Qwen3 思考模式（thinking mode）。
                          启用后模型会先在 <think>...</think> 内推理，
                          最终回复中自动剥离思考内容，只返回答案部分。

        返回
        ----
        模型生成的字符串回复。
        """
        if self.backend == "transformers":
            return self._chat_transformers(user_message, system_message, enable_thinking)
        else:  # vllm
            return self._chat_vllm(user_message, system_message, enable_thinking)

    def chat_json(
        self,
        user_message: str,
        system_message: str = "",
        enable_thinking: bool = False,
    ) -> dict | list:
        """
        向模型发送消息，并将回复自动解析为 Python 的 dict 或 list。

        当你需要结构化输出（如特征列表、预测结果）时使用此方法。
        会自动处理模型在 JSON 前后加说明文字的情况。

        返回
        ----
        解析后的 Python dict 或 list。如果解析失败，抛出 ValueError。
        """
        prompt = user_message + "\n\nIMPORTANT: Return only valid JSON, no additional text."
        # chat() 内部已通过 _strip_thinking() 剥离推理过程，reply 为干净文本
        reply = self.chat(prompt, system_message, enable_thinking=enable_thinking)

        # 以干净文本为主，兜底再跑一次 _strip_thinking（防止极端情况下 chat() 未完全剥离）
        for candidate in (reply, _strip_thinking(reply)):
            try:
                return _extract_json_from_text(candidate)
            except (json.JSONDecodeError, ValueError):
                pass

        raise ValueError(
            f"无法从模型回复中解析出 JSON。\n"
            f"原始回复（前 400 字）：\n{reply[:400]}"
        )

    # ----------------------------------------------------------
    # 内部推理实现
    # ----------------------------------------------------------

    def _chat_transformers(self, user_msg: str, sys_msg: str, enable_thinking: bool = False) -> str:
        """transformers 后端的实际推理逻辑。"""
        import torch

        messages = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": user_msg})

        # apply_chat_template：把消息列表转为模型能理解的输入字符串。
        # Qwen3/3.5 支持 enable_thinking 参数：
        #   True  → template 末尾追加 <think>，模型生成推理后输出 </think>答案
        #   False → template 末尾追加 <think>\n\n</think>，模型直接生成答案
        # 旧版 tokenizer 不支持此参数时降级：
        #   · thinking=True  → 使用默认模板（Qwen3 默认开启 thinking，行为正确）
        #   · thinking=False → 用默认模板，模型仍可能输出 thinking；
        #                      _strip_thinking() 会在解码后兜底清理
        base_kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            text = self._tokenizer.apply_chat_template(
                messages, **base_kwargs, enable_thinking=enable_thinking,
            )
        except TypeError:
            text = self._tokenizer.apply_chat_template(messages, **base_kwargs)

        # tokenize：把字符串转为 token ID 张量，移到模型所在设备
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        input_len = inputs.input_ids.shape[1]

        # 推理生成
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # 截取新生成的 token（去掉输入部分），解码为字符串
        new_token_ids = output_ids[0][input_len:]
        reply = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)

        # 始终剥离 thinking（enable_thinking=False 的 fallback 路径也可能带出推理内容）
        return _strip_thinking(reply)

    def _chat_vllm(self, user_msg: str, sys_msg: str, enable_thinking: bool = False) -> str:
        """vLLM 后端的实际推理逻辑（通过 HTTP 调用本地 vLLM 服务）。"""
        messages = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": user_msg})
        kwargs: dict = dict(
            model=self._model_name,
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        # 显式传递 enable_thinking，避免 vLLM 使用默认模板（Qwen3 默认开启 thinking）
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        response = self._vllm_client.chat.completions.create(**kwargs)
        reply = response.choices[0].message.content.strip()
        # 始终剥离 thinking（兜底，防止服务端未完全生效）
        return _strip_thinking(reply)

    # ----------------------------------------------------------
    # 辅助工具
    # ----------------------------------------------------------

    def _print_gpu_usage(self) -> None:
        """打印当前 GPU 显存使用情况，方便确认模型是否正确加载到 GPU。"""
        try:
            import torch
            if not torch.cuda.is_available():
                print("      （PyTorch CUDA 不可用，LLM 在 CPU 运行；cuML GPU 训练不受影响）")
                return
            for i in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                used = torch.cuda.memory_allocated(i) / 1024**3
                print(f"      GPU {i}: 已用 {used:.1f} GB / 共 {total:.1f} GB")
        except Exception:
            pass  # 显存信息获取失败不影响主流程
