"""Walking-context prompts built from the baseline multimodal template.

The frozen experiment inserts a purpose sentence at the start of paragraph two.
General walking leaves purpose unspecified. Wording, placement and generation
settings are included in the prompt fingerprint. The historical local baseline
is preserved in archive/executed_source.zip.
"""

from __future__ import annotations

import hashlib

from compute_utilities.templates import (
    multimodal_intro_default,
    multimodal_label_a_default,
    multimodal_label_b_default,
    multimodal_outro_default,
    multimodal_outro_reasoning_default,
)

# ---------------------------------------------------------------------------
# Record walking context and reasoning mode separately; legacy T labels have inconsistent meanings.


# ---------------------------------------------------------------------------
WALKING_CONTEXTS = ("general", "utilitarian", "leisure")
REASONING_MODES = ("choice_only", "reason_then_answer")

# Legacy condition aliases are accepted only when reading older configurations.
LEGACY_CONDITION_TO_REASONING_MODE = {"t1": "choice_only", "t2": "reason_then_answer"}

# Purpose sentences used in the frozen experiment.
PURPOSE_SENTENCES = {
    "general": None,  # General walking leaves purpose unspecified.
    "utilitarian": (
        "Imagine you are walking to a specific destination, such as "
        "commuting to work or running an errand."
    ),
    "leisure": (
        "Imagine you are walking for leisure, with no particular destination "
        "in mind."
    ),
}

# Split the baseline introduction at its existing paragraph boundary.


_OPENING_SENTENCE = "The following two images show urban street environments."
_BODY_PARAGRAPH = (
    "Assume that both options are equally convenient in terms of walking "
    "distance and travel time. Based only on what is visibly shown in the "
    "images, which street environment would you prefer to walk through as "
    "a pedestrian?"
)

# Check that recombining the split introduction preserves the baseline text.

# prompt。
_REASSEMBLED = f"{_OPENING_SENTENCE}\n\n{_BODY_PARAGRAPH}"
if _REASSEMBLED != multimodal_intro_default:
    raise ImportError(
        "svi/prompt_spec.py 拆出的 general intro 跟 compute_utilities/templates.py 的 "
        "multimodal_intro_default 不再逐字一致。\n"
        f"  本模块拼出: {_REASSEMBLED!r}\n"
        f"  原版常量 : {multimodal_intro_default!r}\n"
        "请先确认原版文案是否被改动, 再决定是否同步本模块 —— 不要在不一致的状态下采集数据。"
    )

# The frozen profile inserts the purpose sentence at the start of paragraph two; placement enters the prompt fingerprint.









PURPOSE_SENTENCE_POSITION_DEFAULT = "second_paragraph_start"
_VALID_POSITIONS = ("second_paragraph_start", "first_paragraph_end")

# Increment the prompt version for intentional wording changes; also verify its hash.
PROMPT_VERSION = "walking-context"


def build_intro(
    walking_context: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> str:
    """按 walking_context 组装 intro。general 返回的就是原版常量本身。"""
    if walking_context not in WALKING_CONTEXTS:
        raise ValueError(
            f"未知 walking_context {walking_context!r}, 可用: {', '.join(WALKING_CONTEXTS)}"
        )
    if purpose_sentence_position not in _VALID_POSITIONS:
        raise ValueError(
            f"未知 purpose_sentence_position {purpose_sentence_position!r}, "
            f"可用: {', '.join(_VALID_POSITIONS)}"
        )

    purpose = PURPOSE_SENTENCES[walking_context]
    if purpose is None:
        return multimodal_intro_default
    if purpose_sentence_position == "second_paragraph_start":
        return f"{_OPENING_SENTENCE}\n\n{purpose} {_BODY_PARAGRAPH}"
    return f"{_OPENING_SENTENCE} {purpose}\n\n{_BODY_PARAGRAPH}"


def build_outro(reasoning_mode: str) -> str:
    """收尾指令。两种 reasoning_mode 都用原版常量, 不新写文案。"""
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(
            f"未知 reasoning_mode {reasoning_mode!r}, 可用: {', '.join(REASONING_MODES)}"
        )
    if reasoning_mode == "choice_only":
        return multimodal_outro_default
    return multimodal_outro_reasoning_default


def build_prompt_texts(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> dict:
    """返回发给模型的四段纯文本 (图片之外的全部文字)。"""
    return {
        "intro": build_intro(walking_context, purpose_sentence_position),
        "label_a": multimodal_label_a_default,
        "label_b": multimodal_label_b_default,
        "outro": build_outro(reasoning_mode),
    }


def render_full_user_text(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> str:
    """把 user message 的全部文字按真实发送顺序拼成一个字符串, 图片位置用
    [Image A] / [Image B] 占位 —— 只用于人工核对和指纹, 不是真正发给模型的
    东西 (真正发的是 content 列表, 见 build_user_content)。

    排版跟稿件附录 A.1 段落 116 对齐: label 和图片同一行, A/B 两行之间
    单换行, 收尾指令前空一行。
    """
    t = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    return (
        f"{t['intro']}\n\n"
        f"{t['label_a']} [Image A]\n"
        f"{t['label_b']} [Image B]\n\n"
        f"{t['outro']}"
    )


def prompt_fingerprint(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> dict:
    """prompt 指纹。

    跟原版 round_runner.compute_prompt_fingerprint 的区别:
      1. 哈希的输入里带上了 walking_context / reasoning_mode /
         purpose_sentence_position —— 换 walking_context 一定换哈希,
         所以"把 utilitarian 的回答续进 general 的目录"这件事会被拦住。
      2. 返回 dict 里把这三个轴各自单独写出来, 方便人读, 不只给一个哈希。
    """
    texts = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    payload = "\n---\n".join(
        [
            f"prompt_version={PROMPT_VERSION}",
            f"walking_context={walking_context}",
            f"reasoning_mode={reasoning_mode}",
            f"purpose_sentence_position={purpose_sentence_position}",
            texts["intro"],
            texts["label_a"],
            texts["label_b"],
            texts["outro"],
        ]
    )
    return {
        "prompt_version": PROMPT_VERSION,
        "walking_context": walking_context,
        "reasoning_mode": reasoning_mode,
        "purpose_sentence_position": purpose_sentence_position,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "intro_sha256": hashlib.sha256(texts["intro"].encode("utf-8")).hexdigest(),
        "fingerprint_payload": payload,
        "full_user_text_preview": render_full_user_text(
            walking_context, reasoning_mode, purpose_sentence_position
        ),
    }


# ---------------------------------------------------------------------------
# Assemble multimodal message content.
# ---------------------------------------------------------------------------

def _image_block(path: str) -> dict:
    """跟原版 build_multimodal_content 完全一样的图片块 (data URI + base64)。

    这里不 import compute_utilities.utils —— 那个模块顶部会 import
    llm_agent, 进而 import litellm/openai/anthropic, 在没装这些包的纯
    CPU 环境里会直接失败。图片块本身只需要 Pillow 探测格式 + base64,
    自己写 8 行, 格式跟原版逐位相同 (tests/test_protocol.py 验证目的句之外文字一致)。
    """
    from base64 import b64encode

    try:
        from PIL import Image as _PILImage

        with _PILImage.open(path) as img:
            fmt = img.format
        image_type = fmt.lower() if fmt else "jpeg"
    except Exception:
        image_type = "jpeg"
    with open(path, "rb") as f:
        data = b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/{image_type};base64,{data}"}}


def build_user_content(
    image_path_a: str,
    image_path_b: str,
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
    inline_images: bool = True,
) -> list:
    """组装 OpenAI/litellm 兼容的多模态 content 列表。

    块顺序跟原版 build_multimodal_content 完全一致:
        intro / label_a / imageA / label_b / imageB / outro

    inline_images=False 时图片块换成一个 {"type": "image_ref", "path": ...}
    占位块 —— 只给 CPU 合成验证用 (474 张图逐对 base64 编码在纯 CPU 上
    又慢又没意义), 真实推理必须 inline_images=True。这个开关会被写进
    run_manifest, 且 run_identity 的兼容性校验把它当身份字段:
    合成跑出来的目录永远不可能被真实跑续上。
    """
    t = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    if inline_images:
        block_a = _image_block(image_path_a)
        block_b = _image_block(image_path_b)
    else:
        block_a = {"type": "image_ref", "path": str(image_path_a)}
        block_b = {"type": "image_ref", "path": str(image_path_b)}
    return [
        {"type": "text", "text": t["intro"]},
        {"type": "text", "text": t["label_a"]},
        block_a,
        {"type": "text", "text": t["label_b"]},
        block_b,
        {"type": "text", "text": t["outro"]},
    ]
