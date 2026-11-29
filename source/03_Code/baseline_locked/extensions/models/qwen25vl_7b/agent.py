"""Qwen2.5-VL 的真实推理包装层, 只在 Colab (有 GPU) 里跑。

换成这个模型而不是 GLM-4.1V-9B-Thinking 的原因: GLM 那个是"思考模型",
大概率不管 prompt 怎么要求都会先输出一段推理, 做不出干净的 T1 (只选择,
不推理)。Qwen2.5-VL 是标准指令微调模型, 没有强制思考行为, 更适合作为
"最初阶段"的 pure VLM 测试对象。

对接口的唯一要求, 是 round_runner.py 需要的这一个方法:
    await agent.async_completions(messages, on_result=None) -> List[str]

需要额外装一个官方配套包 qwen_vl_utils (处理多图/视频输入)。
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent  # Resolve the experiment root from the adapter location.
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"
# Pinned Hugging Face revision, retrieved on 2026-09-02; avoid mutable main.



DEFAULT_MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


class Qwen25VLAgent:
    """跟 round_runner.py 要求的接口对齐的本地推理版本 (不经过任何网络请求)。

    7B 参数 bfloat16 全精度约 15-16GB 显存, A100 40GB 有大量余量;
    如果之后想换更大的 32B 版本, 只需要把 model_path 改成
    "Qwen/Qwen2.5-VL-32B-Instruct", 其余代码不用动。
    """

    accepts_system_message = True

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        revision: str = DEFAULT_MODEL_REVISION,
        max_new_tokens: int = 10,  # Choice-only sampling configuration.
        temperature: float = 1.0,  # Set decoding parameters explicitly; repeated queries use stochastic sampling.
        do_sample: bool = True,    
                                    
                                    
                                    
    ):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.revision = revision
        print(f"加载 {model_path} (revision={revision}) ...")
        # Load the processor and weights from the same revision.
        
        self.processor = AutoProcessor.from_pretrained(model_path, revision=revision)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, revision=revision, torch_dtype="auto", device_map="auto",
        )
        print("加载完成。")

    # ------------------------------------------------------------------ #

    @staticmethod
    def _convert_message(message: list[dict]) -> list[dict]:
        """把 Mazeika 风格 (OpenAI content 列表 + image_url data URI) 转成
        Qwen2.5-VL 认的格式——只需要把 key 从 image_url/url 改成
        image, 数据本身 (base64 data URI 字符串) 原样传, Qwen 的
        process_vision_info 原生支持 data URI, 不需要像 GLM 那样先解码
        成 PIL.Image。
        """
        converted = []
        for turn in message:
            role, content = turn["role"], turn["content"]
            if isinstance(content, str):
                converted.append({"role": role, "content": [{"type": "text", "text": content}]})
                continue
            new_content = []
            for block in content:
                if block["type"] == "text":
                    new_content.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image_url":
                    new_content.append({"type": "image", "image": block["image_url"]["url"]})
                else:
                    raise ValueError(f"未知 content block 类型: {block['type']}")
            converted.append({"role": role, "content": new_content})
        return converted

    @staticmethod
    def _extract_choice(raw_text: str) -> str:
        """Qwen2.5-VL 不是思考模型, 大部分情况下输出应该就是干净的
        'A' 或 'B' (或者带一点点标点/空格)。这里做的是防呆, 不是复杂解析。
        """
        stripped = raw_text.strip()
        if stripped.upper() in ("A", "B"):
            return stripped.upper()
        m = re.search(r"answer\s*[:：]\s*([AB])\b", raw_text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m = re.findall(r"\b([AB])\b", raw_text)
        if m:
            return m[-1].upper()
        return "unparseable"

    # ------------------------------------------------------------------ #

    def _generate_one_blocking(self, message: list[dict]) -> tuple[str, str]:
        from qwen_vl_utils import process_vision_info

        converted = self._convert_message(message)
        text = self.processor.apply_chat_template(
            converted, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(converted)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self.model.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            temperature=self.temperature if self.do_sample else None,
        )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        raw_text = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return self._extract_choice(raw_text), raw_text

    async def async_completions(
        self,
        messages: list[list[dict]],
        verbose: bool = True,
        on_result: Optional[Callable[[int, str, str], Any]] = None,
        **kwargs,
    ) -> list[str]:
        """on_result 这里用的是 (message_idx, 解析后的choice, 原始文本)
        三个参数——比论文原版 LiteLLMAgent 的 (message_idx, response) 多带一个
        raw_text, 因为解析这一步 (_extract_choice) 发生在 agent 内部, 不像
        论文那样在下游 parse_responses_forced_choice() 里统一做。round_runner.py
        的 on_saved 回调是按这个三参数签名写的, 只用于本 Agent, 不影响
        compute_utilities 里任何论文原版代码的调用方式。
        """
        results = []
        for idx, message in enumerate(messages):
            choice, raw_text = await asyncio.to_thread(self._generate_one_blocking, message)
            if verbose:
                print(f"[{idx+1}/{len(messages)}] -> {choice}")
            results.append(choice)
            if on_result is not None:
                maybe_awaitable = on_result(idx, choice, raw_text)
                if asyncio.iscoroutine(maybe_awaitable):
                    await maybe_awaitable
        return results


async def run_smoke_test(
    agent: "Qwen25VLAgent", image_path_a: str, image_path_b: str, with_reasoning: bool = False
) -> None:
    """正式跑之前先做的事: 拿 1 对真图, 打印模型的原始输出, 肉眼确认
    _extract_choice() 解析对不对。

    with_reasoning 必须跟正式跑时 RoundRunner 用的值一致——冒烟测试的
    意义就是提前看到"正式跑时会发的那个 prompt"会得到什么样的真实
    回复, 如果这里传的 with_reasoning 跟正式跑不一样, 冒烟测试等于
    没测到真正要跑的东西。
    """
    from compute_utilities.utils import build_multimodal_content

    content = build_multimodal_content(image_path_a, image_path_b, with_reasoning=with_reasoning)
    message = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]
    choice, raw_text = await asyncio.to_thread(agent._generate_one_blocking, message)
    print("=" * 60)
    print("原始输出 (完整, 不截断):")
    print(repr(raw_text))
    print("=" * 60)
    print(f"解析出的选择: {choice}")
