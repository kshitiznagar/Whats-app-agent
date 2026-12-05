"""Local LLM inference engine powered by PyTorch and Hugging Face Transformers."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from config import LLMConfig


@dataclass
class GenerationResult:
    """Structured response returned by LocalLLMEngine."""

    text: str
    model_name: str
    device: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.latency_seconds <= 0:
            return 0.0
        return self.completion_tokens / self.latency_seconds


def resolve_device_and_dtype(
    requested_device: str = "auto",
    requested_dtype: str = "auto",
) -> tuple[str, torch.dtype]:
    """Select the best PyTorch device and floating-point dtype for local inference."""
    if requested_device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = requested_device

    if requested_dtype == "auto":
        dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
    else:
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if requested_dtype.lower() not in dtype_map:
            raise ValueError(f"Unsupported dtype: {requested_dtype}")
        dtype = dtype_map[requested_dtype.lower()]

    return device, dtype


def format_chat_prompt(
    tokenizer: object,
    messages: list[dict[str, str]],
) -> str:
    """Format chat messages using the tokenizer's chat template or a plain fallback."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    lines = [f"{msg['role'].upper()}: {msg['content']}" for msg in messages]
    lines.append("ASSISTANT:")
    return "\n".join(lines)


class LocalLLMEngine:
    """Loads and runs a local Hugging Face causal language model."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self.device, self.torch_dtype = resolve_device_and_dtype(
            self.config.device,
            self.config.dtype,
        )
        self.tokenizer = None
        self.model = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        """Download (if uncached) and load the tokenizer and model onto the target device."""
        if self.is_loaded:
            return

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            dtype=self.torch_dtype,
        )
        model.to(self.device)
        model.eval()

        self.tokenizer = tokenizer
        self.model = model

    def _prepare_inputs(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        self.load()
        prompt_text = format_chat_prompt(self.tokenizer, messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        return {key: tensor.to(self.device) for key, tensor in inputs.items()}

    def _build_generation_kwargs(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> dict:
        temp = self.config.temperature if temperature is None else temperature
        top_p_val = self.config.top_p if top_p is None else top_p
        max_tokens = (
            self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        )

        kwargs: dict = {
            **inputs,
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temp > 0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temp
            kwargs["top_p"] = top_p_val
        else:
            kwargs["do_sample"] = False
            kwargs["temperature"] = None
            kwargs["top_p"] = None
            kwargs["top_k"] = None
        return kwargs

    def generate_reply(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> GenerationResult:
        """Generate a complete reply for a list of {role, content} messages."""
        inputs = self._prepare_inputs(messages)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        gen_kwargs = self._build_generation_kwargs(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(**gen_kwargs)
        latency = time.perf_counter() - start

        generated_ids = output_ids[0][prompt_tokens:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            model_name=self.config.model_name,
            device=self.device,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(generated_ids.shape[-1]),
            latency_seconds=latency,
        )

    def stream_reply(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Iterator[str]:
        """Yield generated text chunks as the model decodes tokens."""
        inputs = self._prepare_inputs(messages)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs = self._build_generation_kwargs(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        gen_kwargs["streamer"] = streamer

        error_holder: list[BaseException] = []

        def _run_generate() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**gen_kwargs)
            except BaseException as exc:  # pragma: no cover - surfaced in caller
                error_holder.append(exc)

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        for chunk in streamer:
            if chunk:
                yield chunk

        thread.join()
        if error_holder:
            raise error_holder[0]

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Convenience single-prompt helper returning only the reply text."""
        messages: list[dict[str, str]] = []
        active_system = (
            self.config.system_prompt if system_prompt is None else system_prompt
        )
        if active_system:
            messages.append({"role": "system", "content": active_system})
        messages.append({"role": "user", "content": prompt})
        return self.generate_reply(messages).text

