"""本地推理模型的可插拔封装。

课程指定 MiniMind，备选 Qwen3-0.6B / MiniCPM-1B。三者接口一致：
给一段 prompt，返回生成的文本。所以这里定义统一接口，具体实现可替换。

【重要】MockLLM 只用于验证链路结构（节点、状态流转、条件边、兜底分支），
**不能用来评估回答质量**。真实回答必须接本地模型。

【提示词与清洗的分工】
- 强格式约束/重复清洗是 MiniMind2(104M) 这类小模型的补丁；
- Qwen3-0.6B 指令遵循好得多，不做小模型式清洗，避免误删合法重复步骤。
- 唯一定义在 src/agent/config.py，这里只 re-export 保持兼容。
"""
from __future__ import annotations

import os
import re
import warnings

from ..agent.config import (EMPTY_REPLY, FAILURE_REPLY, NO_RESULT_REPLY,
                            SYSTEM_PROMPT_MINIMIND, SYSTEM_PROMPT_QWEN3,
                            STRICT_SUFFIX)

# 兼容 re-export：外部仍可从 llm.base 导入这些符号
SYSTEM_PROMPT = SYSTEM_PROMPT_MINIMIND


def clean_answer(text: str, enabled: bool = True) -> str:
    """去掉小模型常见的重复退化（MiniMind2 专用；Qwen3 默认关闭）。

    【为什么改相邻去重】原实现用全局 seen 集合，会误删"不同步骤但文字相同"
    的合法内容（如连续两步都写「按下确认键」）。MiniMind2 的退化特征是
    "抄完最后一步再抄一遍"——相邻去重足够捕捉，且不会误伤非相邻内容。
    """
    if not text or not enabled:
        return text
    out: list[str] = []
    prev_key: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        # 只剩编号的残行（"3." / "3、" / "3"）
        if re.fullmatch(r"\d+\s*[.、)）]?", line):
            continue
        key = re.sub(r"^\d+\s*[.、)）]?\s*", "", line)
        # 只和上一条有效行比较，不用全局集合
        if key and key == prev_key:
            continue
        prev_key = key
        out.append(line)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def build_prompt(question: str, context_blocks: list[str], *,
                 style: str = "minimind", strict: bool = False,
                 system_prompt: str | None = None,
                 context_text: str = "") -> str:
    """拼 RAG prompt。资料带编号和来源标注，便于模型引用。

    style: "minimind" 用强约束；"qwen3" 用轻量约束。
    strict=True 时追加逐字引用后缀（用于 medium 档召回）。
    """
    if context_blocks:
        ctx = "\n\n".join(context_blocks)
    else:
        ctx = "（无可用资料）"
    sys = system_prompt or (SYSTEM_PROMPT_QWEN3 if style == "qwen3"
                            else SYSTEM_PROMPT_MINIMIND)
    if strict:
        sys = sys + STRICT_SUFFIX
    extra = (f"【补充上下文（仅用于理解指代，不作为事实依据）】\n{context_text.strip()}\n\n"
             if context_text and context_text.strip() else "")
    return f"{sys}\n\n{extra}【资料】\n{ctx}\n\n【问题】{question}\n\n【回答】"


class LLMBase:
    name = "base"

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        raise NotImplementedError

    @property
    def available(self) -> bool:
        return True

    @property
    def prompt_style(self) -> str:
        """返回该模型适用的提示词风格：minimind / qwen3 / mock。"""
        return "minimind"


class MockLLM(LLMBase):
    """占位实现：不做真实推理，只把资料摘要出来。

    ⚠️ 只用于验证 LangGraph 链路（节点顺序、状态传递、条件边、兜底），
    回答质量无意义。验收前必须换成真实模型。
    """
    name = "mock"

    @property
    def prompt_style(self) -> str:
        return "mock"

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        m = re.search(r"【资料】\n(.*?)\n\n【问题】", prompt, re.S)
        ctx = m.group(1).strip() if m else ""
        if not ctx or ctx == "（无可用资料）":
            return NO_RESULT_REPLY
        blocks = [b.strip() for b in ctx.split("\n\n") if b.strip()][:2]
        picked = []
        for b in blocks:
            # 直接照抄资料正文（去掉 [i] 编号），不改写、不加前缀套话。
            # 这样 MockLLM 的输出能通过 verify_citation 的词面守卫，
            # 便于验证完整链路；它依然不能评估回答质量。
            body = re.sub(r"^\[\d+\]\s*", "", b)
            picked.append(body.strip())
        return "\n".join(picked)


class ModelConfigError(RuntimeError):
    """模型配置不满足要求（如缺少 chat template）。"""


class HFLocalLLM(LLMBase):
    """transformers 本地推理。适配 MiniMind / Qwen3-0.6B / MiniCPM-1B。"""

    def __init__(self, model_path: str, device: str | None = None,
                 torch_dtype: str = "auto", chat_mode: str = "auto",
                 enable_thinking: bool = False,
                 max_new_tokens: int = 256,
                 do_sample: bool = False,
                 repetition_penalty: float = 1.05):
        self.model_path = model_path
        self._device = device
        self._dtype = torch_dtype
        self._chat_mode = chat_mode
        self._enable_thinking = enable_thinking
        self._max_new_tokens = max_new_tokens
        self._do_sample = do_sample
        self._rep_penalty = repetition_penalty
        self._model = None
        self._tok = None
        self.name = "hf:" + os.path.basename(model_path.rstrip("/\\"))
        low = self.name.lower()
        self._style = "qwen3" if "qwen" in low else "minimind"

    @property
    def prompt_style(self) -> str:
        return self._style

    def _has_chat_template(self) -> bool:
        return bool(getattr(self._tok, "chat_template", None))

    def _ensure(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True)

        # ---- chat template 检查：不得静默降级 ----
        if self._chat_mode == "template" and not self._has_chat_template():
            raise ModelConfigError(
                "模型 %s 没有 chat_template，但调用方要求 chat_mode='template'。"
                "请换用带模板的模型或显式传 chat_mode='raw'。" % self.model_path)
        if self._chat_mode == "auto" and not self._has_chat_template():
            warnings.warn(
                "模型 %s 没有 chat_template，退回原始 prompt 模式。"
                "建议确认这是预期行为。" % self.model_path, RuntimeWarning)

        # ---- dtype：CPU 强制 fp32（修复显式 fp16/bf16 的坑）----
        on_cuda = torch.cuda.is_available()
        if not on_cuda:
            dtype = torch.float32
            if self._dtype != "auto":
                requested = getattr(torch, self._dtype, None)
                if requested in (torch.float16, torch.bfloat16):
                    warnings.warn(
                        "CPU 上不支持 %s 的稳定推理，已强制使用 float32。" % self._dtype,
                        RuntimeWarning)
        else:
            if self._dtype == "auto":
                dtype = torch.bfloat16 if self._style == "qwen3" else torch.float16
            else:
                dtype = getattr(torch, self._dtype, torch.float16)

        # 【修复死代码】原实现 try: kwargs["dtype"]=dtype except ... 永不抛异常。
        # 正确做法是把 from_pretrained 调用包在 try 里，按 TypeError 回退参数名。
        kwargs = {"trust_remote_code": True, "dtype": dtype}
        try:
            self._model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dtype
            self._model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)

        self._model = self._model.to(self._device or ("cuda" if on_cuda else "cpu"))
        self._model.eval()
        self.device = str(self._model.device)

    def _render_prompt(self, prompt: str) -> str:
        """用 chat template 渲染；Qwen3 关闭 thinking。"""
        if self._chat_mode == "raw" or not self._has_chat_template():
            return prompt
        messages = [{"role": "user", "content": prompt}]
        if self._style == "qwen3" and not self._enable_thinking:
            try:
                return self._tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
            except TypeError:
                pass
        return self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def _strip_thinking(self, text: str) -> str:
        """兜底剥离残留的 <think>...</think>。"""
        if self._style == "qwen3" and not self._enable_thinking:
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        return text.strip()

    def generate(self, prompt: str, max_new_tokens: int | None = None) -> str:
        self._ensure()
        import torch

        text = self._render_prompt(prompt)
        inputs = self._tok(text, return_tensors="pt").to(self._model.device)
        n = max_new_tokens if max_new_tokens is not None else self._max_new_tokens
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=n,
                do_sample=self._do_sample,
                repetition_penalty=self._rep_penalty,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        decoded = self._tok.decode(gen, skip_special_tokens=True)
        return self._strip_thinking(decoded)

    @property
    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False


def load_llm(model_path: str | None = None, allow_mock: bool = True,
             model_name: str | None = None) -> LLMBase:
    """按配置加载本地模型。

    优先级：model_path 参数 > model_name 参数 > 环境变量 AGENT_MODEL
            > configs/agent.json 的 model.default > MockLLM。
    【修复】原实现按字母序扫描会误选 MiniMind2（M<Q），与用户选定 Qwen3 冲突。
    """
    from ..agent.config import load_config
    cfg = load_config()

    if model_path:
        return HFLocalLLM(model_path, enable_thinking=cfg.model.enable_thinking,
                          max_new_tokens=cfg.model.max_new_tokens,
                          do_sample=cfg.model.do_sample,
                          repetition_penalty=cfg.model.repetition_penalty)

    name = model_name or os.environ.get("AGENT_MODEL") or cfg.model.default
    if name and name != "mock":
        # ollama 托管的 4B：不读本地权重目录，由 ollama 服务管理 GPU 卸载
        if name == "qwen3-4b":
            from .ollama_backend import OllamaLLM
            return OllamaLLM(
                model="qwen3-4b-rag",
                max_new_tokens=cfg.model.max_new_tokens,
                repeat_penalty=cfg.model.repetition_penalty)
        path = cfg.model.paths.get(name)
        if path:
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            full = path if os.path.isabs(path) else os.path.join(root, path)
            if os.path.isdir(full) and os.path.exists(os.path.join(full, "config.json")):
                return HFLocalLLM(full, enable_thinking=cfg.model.enable_thinking,
                                  max_new_tokens=cfg.model.max_new_tokens,
                                  do_sample=cfg.model.do_sample,
                                  repetition_penalty=cfg.model.repetition_penalty)

    if allow_mock:
        warnings.warn(
            "未找到匹配的本地推理模型，使用 MockLLM。它只验证链路，不代表回答质量。",
            RuntimeWarning)
        return MockLLM()
    raise FileNotFoundError("未找到本地推理模型")
