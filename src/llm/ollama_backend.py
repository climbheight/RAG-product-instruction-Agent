"""Ollama HTTP 后端：4B 演示模型走本机 ollama 服务，GPU 卸载由 ollama 管理。

为什么不直接用 transformers 加载 4B：
  1. 项目 venv 里是 torch 2.15.0+cpu，CUDA 版 torch 重下约 2.5GB，还要重排环境；
  2. 4B bf16 直接放 8GB 显存偏紧；ollama 用 Q4_K_M 量化权重 + 分层卸载，显存占用可控；
  3. 推理进程独立于 API 进程，崩了不拖垮检索链路，和 spy-void 的 llama.cpp 路线同构。

接口与 HFLocalLLM 对齐：generate(prompt, max_new_tokens) -> str；prompt_style="qwen3"。
prompt 仍是 build_prompt 拼好的单段文本（系统约束 + 资料 + 问题），作为一条 user 消息发出，
与 HFLocalLLM._render_prompt 的单消息做法保持一致。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .base import LLMBase


class OllamaLLM(LLMBase):
    def __init__(self, model: str = "qwen3-4b-rag",
                 host: str | None = None,
                 max_new_tokens: int = 512,
                 num_ctx: int = 8192,
                 repeat_penalty: float = 1.05,
                 temperature: float = 0.0,
                 timeout: float = 180.0):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST")
                     or "http://127.0.0.1:11434").rstrip("/")
        self._max_new_tokens = max_new_tokens
        self._num_ctx = num_ctx
        self._rep_penalty = repeat_penalty
        self._temperature = temperature
        self._timeout = timeout
        self.name = f"ollama:{model}"
        self._available: bool | None = None

    @property
    def prompt_style(self) -> str:
        return "qwen3"

    @property
    def available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            self._get("/api/tags", timeout=2.0)
            self._available = True
        except Exception:
            self._available = False
        return self._available

    # ------------------------------------------------------------ 内部
    def _get(self, path: str, timeout: float | None = None):
        req = urllib.request.Request(self.host + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout or self._timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.host + path, data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _strip_thinking(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = re.sub(r"^think\b.*?(?=\n\S)", "", text, flags=re.S)
        return text.strip()

    # ------------------------------------------------------------ 契约
    def generate(self, prompt: str, max_new_tokens: int | None = None) -> str:
        n = max_new_tokens if max_new_tokens is not None else self._max_new_tokens
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # Qwen3 关闭长思考；ollama 不识别该字段时会忽略，下面再兜底剥离
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self._temperature,
                "num_predict": n,
                "num_ctx": self._num_ctx,
                "repeat_penalty": self._rep_penalty,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        }
        try:
            data = self._post("/api/chat", payload)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"无法连接本机 ollama（{self.host}）：{exc.reason}。"
                "请先启动 ollama 服务并拉取模型。") from exc

        msg = data.get("message") or {}
        content = (msg.get("content") or "").strip()
        if not content:
            # 思考被拆到 thinking 字段；预算内没写出答案时，拼接后剥思考块兜底
            combined = (msg.get("thinking") or "") + "\n" + content
            content = self._strip_thinking(combined)
        return self._strip_thinking(content)
