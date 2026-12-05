"""Qwen2.5-VL inference and message conversion for a local Colab GPU runtime."""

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
    """Local Qwen2.5-VL inference adapter with incremental response callbacks."""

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
        print(f"Loading {model_path} (revision={revision}) ...")
        # Load the processor and weights from the same revision.
        
        self.processor = AutoProcessor.from_pretrained(model_path, revision=revision)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, revision=revision, torch_dtype="auto", device_map="auto",
        )
        print("Model loaded.")

    # ------------------------------------------------------------------ #

    @staticmethod
    def _convert_message(message: list[dict]) -> list[dict]:
        """Convert OpenAI image_url blocks to Qwen image blocks while preserving data URIs and message order."""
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
                    raise ValueError(f"Unknown content block type: {block['type']}")
            converted.append({"role": role, "content": new_content})
        return converted

    @staticmethod
    def _extract_choice(raw_text: str) -> str:
        """Recover an A/B choice using the legacy adapter parsing rules."""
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
        """Generate sequential responses and optionally call on_result(index, choice, raw_text)."""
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
    """Display one raw response and its parsed choice using the requested reasoning mode."""
    from compute_utilities.utils import build_multimodal_content

    content = build_multimodal_content(image_path_a, image_path_b, with_reasoning=with_reasoning)
    message = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]
    choice, raw_text = await asyncio.to_thread(agent._generate_one_blocking, message)
    print("=" * 60)
    print("Raw output (complete):")
    print(repr(raw_text))
    print("=" * 60)
    print(f"Parsed choice: {choice}")
