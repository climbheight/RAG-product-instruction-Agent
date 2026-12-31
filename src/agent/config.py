"""Agent 配置单点化：阈值、话术、提示词、开关的唯一定义。

设计原则：
- 所有硬编码集中在这里；graph.py / base.py / vectorstore.py 从这里读。
- configs/agent.json 可覆盖 dataclass 默认值，便于不改代码调参。
- 阈值变更必须同步 README 的实测说明——0.56 是标定值，不是拍的。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "configs", "agent.json")


# ---------------------------------------------------------------- 系统提示词
# 【为什么分模型】实测：
#   MiniMind2(104M) 宽松 prompt 会编造"输入 wi-fi --version"这类手册里没有的操作，
#   必须靠强格式约束把它按在原文上；
#   Qwen3-0.6B 指令遵循好得多，同样的强约束（尤其"不要重复""不要客套"）
#   反而伤答案自然度，且会与小模型的重复清洗职责重叠。
#   所以：给 MiniMind 强约束，给 Qwen3 轻量约束，各司其职。
SYSTEM_PROMPT_MINIMIND = """你是产品使用手册助手。请严格依据【资料】回答【问题】。

要求：
1. 只使用【资料】中的内容，不得补充资料以外的任何操作、按键或参数。
2. 如果【资料】不足以回答，直接回复「手册中没有找到相关说明」，不要猜测。
3. 如果资料里是操作步骤，请按顺序分条列出，每条一行，格式如「1. 具体操作」。
4. 照抄资料里的按键名、菜单路径和数值，不要改写。
5. 不要重复同一条内容，不要在结尾加总结或客套话。"""

SYSTEM_PROMPT_QWEN3 = """你是产品使用手册助手。请严格依据【资料】回答【问题】。

要求：
1. 只使用【资料】中的信息。资料里没有的操作、按键、参数，一律不要补充。
2. 如果资料不足以回答，直接说「手册中没有找到相关说明」，不要猜测。
3. 照抄资料里的按键名、菜单路径和数值，不要改写。
4. 操作步骤按原文顺序列出，简洁作答。"""

# medium 档追加的严格后缀（召回分数不够高时收紧）
STRICT_SUFFIX = "\n\n注意：本次检索到的资料相关度一般，请逐字引用原文，不要自行概括或补全。"

# ---------------------------------------------------------------- 兜底话术
NO_RESULT_REPLY = (
    "抱歉，在已入库的 16 份产品手册中没有检索到与该问题相关的内容。\n\n"
    "建议：\n"
    "- 换一种说法描述问题（例如把「连不上」改成「如何连接 Wi-Fi」）\n"
    "- 确认问题所属的产品是否在支持范围内\n"
    "- 如果问题涉及具体型号，请在问题中说明型号"
)
FAILURE_REPLY = (
    "检索过程出现异常，暂时无法给出可靠回答。\n\n"
    "为避免给出错误信息，本次不作答。请稍后重试，或换一种说法提问。"
)
EMPTY_REPLY = "请先输入问题。例如：石头扫地机启动前需要清理地面上的什么？"
CITATION_FAIL_REPLY = (
    "模型生成的回答未能通过手册原文核对，为避免给出不准确的信息，"
    "系统已改为直接摘录手册原文片段，请查看下方的原文摘录。"
)

# 错误码 → 兜底话术（唯一映射）
REPLIES = {
    "EMPTY_QUESTION": EMPTY_REPLY,
    "RETRIEVE_ERROR": FAILURE_REPLY,
    "GENERATE_ERROR": FAILURE_REPLY,
    "NO_RELEVANT_CHUNK": NO_RESULT_REPLY,
    "CITATION_CHECK_FAILED": CITATION_FAIL_REPLY,
    "IMAGE_RETRIEVE_ERROR": FAILURE_REPLY,  # 实际不触发图片失败话术（不阻断答案）
}


# ---------------------------------------------------------------- 配置对象
@dataclass(frozen=True)
class Thresholds:
    # 余弦阈值：2026-12-28 在 20 题回归集上复测（无关 top-1 最高 0.389，相关最低 0.509）
    # 人工选的保守工作点，不是公式算出来的（脚本中点 0.45）。扩充标定集 127 正例/30 负例显示
    # 单一全局阈值无法拦住库外品牌题（17/30 误放），详见 docs/chunking-strategy.md §七。
    min_chunk_score: float = 0.56
    medium_chunk_score: float = 0.65   # 0.56~0.65 走严格 prompt
    # 双条件门控：向量分数不够时，词面覆盖够高也放行（独立于融合排序的第二判据）。
    # 20 题里无关题最大覆盖 0.156/0.163；但扩充 30 负例里库外品牌题最高 0.418，词面门控单独拦不住，
    # 需配合产品限定/品牌校验（docs/chunking-strategy.md §七）。
    min_lexical_coverage: float = 0.25
    # 混合检索：向量余弦 + 二元组 BM25。hybrid_pool 与 rrf_k 仅在 hybrid_fusion="rrf" 回退模式生效；
    # score 模式对 doc_filter 内全部候选做精确余弦与 BM25 归一融合。
    hybrid_pool: int = 20
    rrf_k: int = 60
    # 融合方式：score=候选范围内 min-max 归一后凸组合（默认）；rrf=BM25+名次倒数融合（回退对照）。
    # hybrid_vector_weight 给向量路，0.5 即等权；2026-12-31 扫描 0.3~0.5 recall@8 均 ≥0.98，
    # 0.4 略高 1 题（207 题里），为避免过拟合取等权。依据 docs/retrieval-ab.json。
    hybrid_fusion: str = "score"
    hybrid_vector_weight: float = 0.5
    min_chunks: int = 1
    figure_score: float = 0.42         # 图片精排：低于此宁可不配图
    # 2026-12-28 A/B：混合检索下 k=6→8，Q13 多召回一个上下文块后模型从拒答转为正确作答；
    # 20 题实测 17 题模型生成全通过（k=6 时 1 题引用校验失败），见 docs/chunking-strategy.md §六
    top_k_chunks: int = 8
    top_k_figures: int = 2
    figure_pool_min: int = 12
    answer_query_chars: int = 300
    # 引用校验（启发式词面守卫，不是语义蕴含）
    min_citation_coverage: float = 0.25
    max_unsupported_ratio: float = 0.30
    check_ngram: int = 3
    max_context_chars: int = 1200
    # small-to-big：命中子块后扩展到章节父块的上限（超了就用子块本身）
    parent_expand_chars: int = 1000


@dataclass(frozen=True)
class Flags:
    enable_query_rewrite: bool = False
    enable_verify: bool = True
    # 混合检索（向量 + 二元组 BM25 分数融合）+ 双条件门控；关掉回退纯向量 0.56 单阈值
    enable_hybrid_retrieval: bool = True
    enable_interrupt: bool = False
    # 命中子块后用章节父块扩展给模型的依据（small-to-big）；关掉即回退子块上下文
    enable_parent_expansion: bool = True
    # Qwen3 没有小模型的重复退化，全局去重会误删合法重复步骤 → 默认关
    clean_answer_by_model: dict = field(default_factory=lambda: {
        "minimind2": True, "mock": False, "qwen3-0.6b": False})


@dataclass(frozen=True)
class ModelConfig:
    # 演示主模型：ollama 托管的 Qwen3-4B（GPU 卸载）；本地 hf 目录仍保留为备选
    default: str = "qwen3-4b"
    paths: dict = field(default_factory=lambda: {
        "qwen3-0.6b": "models/Qwen3-0.6B",
        "minimind2": "models/MiniMind2",
    })
    max_new_tokens: int = 512
    enable_thinking: bool = False     # Qwen3 必须关，否则 CPU/演示慢到不可接受
    do_sample: bool = False
    repetition_penalty: float = 1.05
    cpu_dtype: str = "float32"        # CPU 上强制 fp32，bf16/fp16 在 CPU 慢且不稳


@dataclass(frozen=True)
class Prompts:
    minimind: str = SYSTEM_PROMPT_MINIMIND
    qwen3: str = SYSTEM_PROMPT_QWEN3
    strict_suffix: str = STRICT_SUFFIX

    def for_style(self, style: str) -> str:
        return self.minimind if style == "minimind" else self.qwen3


@dataclass(frozen=True)
class AgentConfig:
    thresholds: Thresholds = field(default_factory=Thresholds)
    flags: Flags = field(default_factory=Flags)
    model: ModelConfig = field(default_factory=ModelConfig)
    prompts: Prompts = field(default_factory=Prompts)
    replies: dict = field(default_factory=lambda: dict(REPLIES))


def load_config(path: str | None = None) -> AgentConfig:
    """加载配置；configs/agent.json 可覆盖 dataclass 默认值。"""
    p = path or CONFIG_PATH
    overrides: dict = {}
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                overrides = json.load(f)
        except (OSError, json.JSONDecodeError):
            overrides = {}   # 配置坏了就退回默认值，不让系统起不来

    def build(cls, key: str):
        raw = overrides.get(key, {})
        if not isinstance(raw, dict):
            return cls()
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    # replies 与 prompts 一般不需要 JSON 覆盖；此处只支持阈值/开关/模型三项
    return AgentConfig(
        thresholds=build(Thresholds, "thresholds"),
        flags=build(Flags, "flags"),
        model=build(ModelConfig, "model"),
    )


def to_dict(cfg: AgentConfig) -> dict:
    """导出为可写回 JSON 的字典（调试用）。"""
    return {
        "thresholds": asdict(cfg.thresholds),
        "flags": asdict(cfg.flags),
        "model": asdict(cfg.model),
    }
