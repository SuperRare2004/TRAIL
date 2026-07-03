"""Implementation details are documented by the public API and repository guide."""
































from __future__ import annotations

import json
import re
from typing import Optional


# ============================================================

# ============================================================

def create_client(llm_config: dict) -> "LocalLLMClient":
    """Implementation details are documented by the public API and repository guide."""










    backend = llm_config.get("backend", "transformers")
    return LocalLLMClient(llm_config)


def _strip_thinking(text: str) -> str:
    """Implementation details are documented by the public API and repository guide."""












    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()


    if "</think>" in text:
        text = text[text.find("</think>") + len("</think>"):].strip()

    return text


def _extract_json_from_text(text: str) -> dict | list:
    """Implementation details are documented by the public API and repository guide."""
    decoder = json.JSONDecoder()


    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass


    for code_block in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I):
        block = code_block.group(1).strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            continue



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

# ============================================================

class LocalLLMClient:
    """Implementation details are documented by the public API and repository guide."""








    def __init__(self, config: dict):
        """Implementation details are documented by the public API and repository guide."""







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

    # ----------------------------------------------------------

    def _init_transformers(self, config: dict) -> None:
        """Implementation details are documented by the public API and repository guide."""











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


        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }
        torch_dtype = dtype_map.get(dtype_str, "auto")

        print(f"[LLM] 正在加载模型：{model_path}")
        print(f"      设备={device}  数据类型={dtype_str}")


        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )



        # "RuntimeError: Tensor.item() cannot be called on meta tensors"。

        torch_has_gpu = torch.cuda.is_available()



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
            resolved_device_map = None
            fallback_device = "cpu"
        else:
            resolved_device_map = device
            fallback_device = None


        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=resolved_device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )


        if fallback_device is not None:
            self._model = self._model.to(fallback_device)

        self._model.eval()

        print(f"[LLM] 模型加载完成 ✓")
        self._print_gpu_usage()

    def _init_vllm(self, config: dict) -> None:
        """Implementation details are documented by the public API and repository guide."""












        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "vllm 后端需要 openai 库！请运行：pip install openai"
            )

        base_url: str = config.get("vllm_base_url", "http://localhost:8000/v1")
        self._model_name: str = config["model_name_or_path"]


        self._vllm_client = OpenAI(api_key="EMPTY", base_url=base_url)

        print(f"[LLM] 已连接 vLLM 服务：{base_url}")
        print(f"      使用模型：{self._model_name}")

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def chat(
        self,
        user_message: str,
        system_message: str = "",
        enable_thinking: bool = False,
    ) -> str:
        """Implementation details are documented by the public API and repository guide."""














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
        """Implementation details are documented by the public API and repository guide."""









        prompt = user_message + "\n\nIMPORTANT: Return only valid JSON, no additional text."

        reply = self.chat(prompt, system_message, enable_thinking=enable_thinking)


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

    # ----------------------------------------------------------

    def _chat_transformers(self, user_msg: str, sys_msg: str, enable_thinking: bool = False) -> str:
        """Implementation details are documented by the public API and repository guide."""
        import torch

        messages = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": user_msg})









        base_kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            text = self._tokenizer.apply_chat_template(
                messages, **base_kwargs, enable_thinking=enable_thinking,
            )
        except TypeError:
            text = self._tokenizer.apply_chat_template(messages, **base_kwargs)


        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        input_len = inputs.input_ids.shape[1]


        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )


        new_token_ids = output_ids[0][input_len:]
        reply = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)


        return _strip_thinking(reply)

    def _chat_vllm(self, user_msg: str, sys_msg: str, enable_thinking: bool = False) -> str:
        """Implementation details are documented by the public API and repository guide."""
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

        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        response = self._vllm_client.chat.completions.create(**kwargs)
        reply = response.choices[0].message.content.strip()

        return _strip_thinking(reply)

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def _print_gpu_usage(self) -> None:
        """Implementation details are documented by the public API and repository guide."""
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
            pass
