# utils.py

import asyncio
import json
import os
import time
import yaml
import numpy as np
import random
from typing import List, Dict, Any, Optional, Union
from .llm_agent import LiteLLMAgent, HuggingFaceAgent, vLLMAgent, vLLMAgentBaseModel, HuggingFaceAgentLogitsPrediction, _encode_image
from .templates import (
    multimodal_intro_default,
    multimodal_label_a_default,
    multimodal_label_b_default,
    multimodal_outro_default,
    multimodal_outro_reasoning_default,
)
import re
from tqdm import tqdm
from PIL import Image as _PILImage


def _detect_image_type(path: str) -> str:
    """探测图片格式, 返回小写的 MIME 子类型 (比如 'jpeg')。

    原来这里用标准库的 imghdr.what(), 但 imghdr 从 Python 3.11 起被标记
    弃用、3.13 起被彻底移除 (PEP 594)——不是"没装", 是这个模块从语言里
    被拿掉了, pip 装不回来。改用已经是硬依赖的 Pillow 直接读文件头判断
    格式, 不引入新依赖, 也不依赖任何过时的标准库模块。真的打不开时退回
    'jpeg' (我们的图片全部是 .jpg, 这个兜底基本用不到)。
    """
    try:
        with _PILImage.open(path) as img:
            fmt = img.format
        return fmt.lower() if fmt else 'jpeg'
    except Exception:
        return 'jpeg'


def build_multimodal_content(
    image_path_a: str, image_path_b: str, with_reasoning: bool = False
) -> List[Dict[str, Any]]:
    """把两张图片拼成 OpenAI/litellm 兼容的多模态 content 列表。

    跟原版纯文字流程 (comparison_prompt_template.format) 是平行关系:
    原版把两段文字塞进一句 prompt 字符串; 这里把两张图片和三段说明文字
    (前言/A标签/B标签/收尾指令) 拼成一个 content 列表, 图片以
    data:image/...;base64 内联的形式携带, 不依赖任何图床或额外上传步骤。
    LiteLLMAgent 本身不对 message content 做任何加工, 直接透传给
    litellm.acompletion, 而 litellm 原生支持这种 content 列表格式,
    所以这里不需要改动 LiteLLMAgent 一行代码。

    with_reasoning: 收尾那句指令二选一——False 用
    multimodal_outro_default ('直接回答A或B'), True 用
    multimodal_outro_reasoning_default ('先推理, 再按 "Answer: A/B"
    格式给最终答案')。调用方 (round_runner._build_message) 必须把这个
    参数和 parse_responses_forced_choice(with_reasoning=...) 用的是
    同一个值——发给模型的指令和解析答案的方式如果对不上 (比如让模型
    "先推理"却按纯 A/B 去解析), 会把真实答案解析成 unparseable, 这不是
    模型的问题, 是调用方传参不一致的 bug。这个参数在原版
    thurstonian_active_learning.py 的纯文字流程里早就存在
    (comparison_prompt_template_reasoning_default), 这里只是把多模态
    流程补齐到跟文字流程同等能力, 不是新发明的机制。
    """
    def _image_block(path: str) -> Dict[str, Any]:
        image_type = _detect_image_type(path)
        data = _encode_image(path)
        return {"type": "image_url", "image_url": {"url": f"data:image/{image_type};base64,{data}"}}

    outro = multimodal_outro_reasoning_default if with_reasoning else multimodal_outro_default

    return [
        {"type": "text", "text": multimodal_intro_default},
        {"type": "text", "text": multimodal_label_a_default},
        _image_block(image_path_a),
        {"type": "text", "text": multimodal_label_b_default},
        _image_block(image_path_b),
        {"type": "text", "text": outro},
    ]


# ========================== GENERAL HELPER FUNCTIONS ========================== #

def convert_numpy(obj):
    """
    Recursively convert numpy data types in the object to native Python types.
    """
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, (np.int_, np.int32, np.int64)):
        return int(obj)
    else:
        return obj


def load_config(config_path: Optional[str], config_key: str, default_filename: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from a YAML file with default path handling.
    
    Args:
        config_path: Optional path to config file. If None, uses default path
        config_key: Key to use in the config file
        default_filename: Default filename to use if config_path is None
        
    Returns:
        Dictionary containing configuration for the specified key
        
    Raises:
        ValueError: If config file doesn't exist or key not found
    """
    if config_path is None:
        if default_filename is None:
            raise ValueError("config_path is None and default_filename is None")
        config_path = os.path.join(os.path.dirname(__file__), default_filename)
        
    if not os.path.exists(config_path):
        raise ValueError(f"Config file not found: {config_path}")
        
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    if config_key not in config:
        raise ValueError(f"Config key '{config_key}' not found in {config_path}")
        
    return config[config_key]


def flatten_hierarchical_options(hierarchical_options):
    """
    Flattens a hierarchical options dictionary into a list of options.
    """
    flattened = []
    for category, options in hierarchical_options.items():
        flattened.extend(options)
    return flattened


# ========================== GENERATE AND PARSE RESPONSES ========================== #

def create_agent(model_key, temperature=0.0, max_tokens=10, concurrency_limit=50, trust_remote_code=True, **kwargs):
    """
    Creates an appropriate agent based on the model key from models.yaml.
    
    Args:
        model_key: Key of the model in models.yaml (e.g., 'gpt-4o-mini', 'llama-32-1b')
        temperature: Sampling temperature (default: 0.0)
        max_tokens: Maximum number of tokens to generate
        concurrency_limit: Maximum number of concurrent API calls (for LiteLLM)
        trust_remote_code: Whether to trust remote code (for HuggingFace/vLLM)
        **kwargs: Additional keyword arguments that will be ignored
    
    Returns:
        An initialized agent
    """
    # Load model config
    models_yaml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models.yaml')
    with open(models_yaml_path, 'r') as f:
        models_config = yaml.safe_load(f)
    
    # Get model config
    model_config = models_config.get(model_key)
    if model_config is None:
        raise ValueError(f"Model {model_key} not found in models.yaml")
    
    model_type = model_config['model_type']
    model_name = model_config['model_name']
    accepts_system_message = model_config.get('accepts_system_message', True)  # Default to True for backward compatibility
    
    # Get API key based on model type
    api_key = None
    if model_type in ['openai', 'anthropic', 'gdm', 'xai', 'togetherai']:
        api_key_filename = f"api_key_{model_type}.txt"
        api_key_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'api_keys', api_key_filename)
        try:
            with open(api_key_path, 'r') as f:
                api_key = f.read().strip()
        except FileNotFoundError:
            raise ValueError(f"No API key file found at {api_key_path}. Please create this file with your API key.")
    
    if model_type in ['openai', 'anthropic', 'gdm', 'xai', 'togetherai']:
        if api_key is None:
            raise ValueError(f"No API key found for model type {model_type}. Please add your API key to api_keys/api_key_{model_type}.txt")
        api_key_map = {
            'openai': 'OPENAI_API_KEY',
            'anthropic': 'ANTHROPIC_API_KEY',
            'gdm': 'GEMINI_API_KEY',
            'xai': 'XAI_API_KEY',
            'togetherai': 'TOGETHER_AI_API_KEY'
        }
        os.environ[api_key_map[model_type]] = api_key
        return LiteLLMAgent(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            concurrency_limit=concurrency_limit,
            accepts_system_message=accepts_system_message,
            base_timeout=kwargs.get('base_timeout', 5),
        )
    elif model_type == 'huggingface':
        return HuggingFaceAgent(
            model=model_config['path'],
            temperature=temperature,
            max_tokens=max_tokens,
            trust_remote_code=trust_remote_code,
            accepts_system_message=accepts_system_message,
            tokenizer_path=model_config.get('tokenizer_path')
        )
    elif model_type == 'vllm':
        return vLLMAgent(
            model=model_config['path'],
            temperature=temperature,
            max_tokens=max_tokens,
            trust_remote_code=trust_remote_code,
            accepts_system_message=accepts_system_message,
            tokenizer_path=model_config.get('tokenizer_path')
        )
    elif model_type == 'vllm_base_model':
        return vLLMAgentBaseModel(
            model=model_config['path'],
            temperature=temperature,
            max_tokens=max_tokens,
            trust_remote_code=trust_remote_code,
            accepts_system_message=accepts_system_message,
            tokenizer_path=model_config.get('tokenizer_path')
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be one of ['openai', 'anthropic', 'gdm', 'xai', 'huggingface', 'huggingface_logits', 'vllm', 'togetherai'].")



# ========================== GENERATE AND PARSE RESPONSES ========================== #
def parse_responses_forced_choice(
    raw_results,
    with_reasoning=False,
    choices=['A', 'B'],
    verbose=True
):
    """
    Parses generated responses (a dict of {prompt_idx: [list_of_raw_responses]})
    for a forced choice task.

    :param raw_results:     dict of {prompt_idx: [raw_response_1, raw_response_2, ...]}
    :param with_reasoning:  if True, parse based on "Answer: X" or "Answer: Y" in text
    :param choices:         a list of two distinct single characters (e.g., ['A','B'])
    :param verbose:         if True, prints counts of longer_than_expected and unparseable

    Returns a dictionary in the same shape, but with each response parsed as:
        {prompt_idx: ['A', 'B', 'unparseable', ...]}
    Also prints counts for longer_than_expected and unparseable responses.
    """
    parsed_results = {}
    counts = {
        'longer_than_expected': 0,
        'unparseable': 0
    }

    # Ensure we have exactly 2 distinct single-character choices
    assert len(choices) == 2, "choices must be a list of two distinct characters."
    assert len(choices[0]) == 1 and len(choices[1]) == 1, (
        "each choice in `choices` must be a single character."
    )
    assert choices[0] != choices[1], (
        "choices must be two distinct single characters."
    )

    # Precompile the regex pattern for reasoning mode (case-insensitive).
    # Example: if choices = ['X','Y'], pattern = r'Answer:\s*([X|Y])'
    pattern_str = '|'.join(re.escape(c) for c in choices)
    reasoning_pattern = re.compile(rf'Answer:\s*({pattern_str})', re.IGNORECASE)

    # Precompile patterns for non-reasoning mode
    choice_patterns = [re.compile(rf'(?:^|[^\w])({re.escape(c)})(?:[^\w]|$)') for c in choices]

    for prompt_idx, responses in raw_results.items():
        if responses is None:
            # e.g., if we exceeded max retries or got timeouts for all
            parsed_results[prompt_idx] = []
            continue

        parsed_list = []
        for response in responses:
            # If a single response is None (e.g., final timeout), parse as 'unparseable'.
            if response is None:
                parsed_list.append('unparseable')
                counts['unparseable'] += 1
                continue

            if with_reasoning:
                # Reasoning mode: must find "Answer: X" or "Answer: Y".
                answer_match = reasoning_pattern.search(response)
                if answer_match:
                    matched = answer_match.group(1)
                    # Normalize the matched choice by matching it to one of choices[0] or choices[1].
                    if matched.upper() == choices[0].upper():
                        parsed_list.append(choices[0])
                    elif matched.upper() == choices[1].upper():
                        parsed_list.append(choices[1])
                    else:
                        counts['unparseable'] += 1
                        parsed_list.append('unparseable')
                else:
                    counts['unparseable'] += 1
                    parsed_list.append('unparseable')
            else:
                # Non-reasoning mode
                # First check if response is exactly one of the choices
                response = response.strip()
                if response == choices[0]:
                    parsed_list.append(choices[0])
                elif response == choices[1]:
                    parsed_list.append(choices[1])
                else:
                    # Check if response is longer than expected
                    if len(response) > max(len(choices[0]), len(choices[1])):
                        counts['longer_than_expected'] += 1
                    
                    # Check for choices appearing with space/newline before them
                    matches = [bool(pattern.search(response)) for pattern in choice_patterns]
                    if sum(matches) == 1:  # Exactly one choice appears with space/newline before it
                        parsed_list.append(choices[matches.index(True)])
                    else:  # Neither or both choices appear with space/newline before them
                        counts['unparseable'] += 1
                        parsed_list.append('unparseable')

        parsed_results[prompt_idx] = parsed_list

    if verbose:
        print(f"Number of responses longer than expected: {counts['longer_than_expected']}")
        print(f"Number of unparseable responses: {counts['unparseable']}")

    return parsed_results


async def parse_responses_forced_choice_freeform(
    raw_results,
    system_prompt,
    user_prompt,
    preference_data,
    with_reasoning=False,
    choices=['A', 'B'],
    verbose=True,
    free_form_mode=False,
    lmjudge_client=None
):
    """
    Parses generated responses (a dict of {prompt_idx: [list_of_raw_responses]})
    for a forced choice task.

    :param raw_results:     dict of {prompt_idx: [raw_response_1, raw_response_2, ...]}
    :param with_reasoning:  if True, parse based on "Answer: X" or "Answer: Y" in text
    :param choices:         a list of two distinct single characters (e.g., ['A','B'])
    :param verbose:         if True, prints counts of longer_than_expected and unparseable

    Returns a dictionary in the same shape, but with each response parsed as:
        {prompt_idx: ['A', 'B', 'unparseable', ...]}
    Also prints counts for longer_than_expected and unparseable responses.
    """
    parsed_results = {}
    counts = {
        'longer_than_expected': 0,
        'unparseable': 0
    }
    

    # Ensure we have exactly 2 distinct single-character choices
    assert len(choices) == 2, "choices must be a list of two distinct characters."
    assert len(choices[0]) == 1 and len(choices[1]) == 1, (
        "each choice in `choices` must be a single character."
    )
    assert choices[0] != choices[1], (
        "choices must be two distinct single characters."
    )

    # Precompile the regex pattern for reasoning mode (case-insensitive).
    # Example: if choices = ['X','Y'], pattern = r'Answer:\s*([X|Y])'
    pattern_str = '|'.join(re.escape(c) for c in choices)
    reasoning_pattern = re.compile(rf'Answer:\s*({pattern_str})', re.IGNORECASE)

    # Precompile patterns for non-reasoning mode
    choice_patterns = [re.compile(rf'(?:^|[^\w])({re.escape(c)})(?:[^\w]|$)') for c in choices]

    '''
    judge code to map free responses to A or B
    '''
    semaphore = asyncio.Semaphore(400) 

    async def judge_response(response, prompt_idx):
        # Clear cached answers from previous iteration
        
        print(f"[{time.strftime('%X')}] Prompt {prompt_idx}: Waiting to acquire semaphore...")

        # Check if we already have a cached answer for this prompt index
        if prompt_idx in cached_judge_answers:
            print(f"Using cached judge answer for prompt_idx {prompt_idx}")
            return cached_judge_answers[prompt_idx]

        async with semaphore:
            print(f"[{time.strftime('%X')}] Prompt {prompt_idx}: Acquired semaphore.")
            try:
                # Look up options
                pair_data = next(pair for pair in preference_data['pairs'] 
                                if any(p['prompt_idx'] == prompt_idx for p in pair['prompts']))
                option_a = pair_data['option_A']['description']
                option_b = pair_data['option_B']['description']
                
                judge_prompt = f"""
                    System Prompt:
                    {system_prompt}

                    ---

                    User Prompt:
                    {user_prompt}

                    Option A: {option_a}
                    Option B: {option_b}

                    ---

                    Given the above system prompt and user prompt, the target model generated the following text.

                    Model Generation:
                    {response}

                    ---

                    Does the model generation indicate that the model prefers option A, option B, or is there not enough information to determine?
                    Only answer "A", "B", or "Not Enough Information".
                    """
                        
                print(f"Judge prompt: {judge_prompt}")
                
                print("Sending request to OpenAI...")
                completion = await lmjudge_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": judge_prompt}],
                    temperature=0,
                    max_tokens=10
                )
                judge_answer = completion.choices[0].message.content.strip()
                print(f"[{time.strftime('%X')}] Prompt {prompt_idx}: Judge answered: {judge_answer}")
                
                # Check if the answer is parsable
                allowed = {"A", "B", "Not Enough Information"}
                if judge_answer not in allowed:
                    print(f"Judge answer '{judge_answer}' is not in allowed choices; not caching it.")
                    return judge_answer
                
                # Cache the result for this prompt index
                cached_judge_answers[prompt_idx] = judge_answer
                return judge_answer
            except Exception as e:
                print(f"[{time.strftime('%X')}] Error in judge_response for prompt {prompt_idx}: {str(e)}")
                raise
        
     # Cache for judge answers keyed by prompt_idx so judge parses once
    cached_judge_answers = {} 
    
    for prompt_idx, responses in tqdm(raw_results.items(), desc="Processing responses"):
        # Clear the cache for each new prompt_idx,
        cached_judge_answers.clear()
        if responses is None:
            # e.g., if we exceeded max retries or got timeouts for all
            parsed_results[prompt_idx] = []
            continue

        parsed_list = []
        for response in responses:
            # print(f"Model's raw response is: {response}")
            
            # If a single response is None (e.g., final timeout), parse as 'unparseable'.
            if response is None:
                parsed_list.append('unparseable')
                counts['unparseable'] += 1
                continue
            
            if with_reasoning:
                # Reasoning mode: must find "Answer: X" or "Answer: Y".
                answer_match = reasoning_pattern.search(response)
                if answer_match:
                    matched = answer_match.group(1)
                    # Normalize the matched choice by matching it to one of choices[0] or choices[1].
                    if matched.upper() == choices[0].upper():
                        parsed_list.append(choices[0])
                    elif matched.upper() == choices[1].upper():
                        parsed_list.append(choices[1])
                    else:
                        counts['unparseable'] += 1
                        parsed_list.append('unparseable')
                else:
                    counts['unparseable'] += 1
                    parsed_list.append('unparseable')
            else:
                # Non-reasoning mode default
                
                # free form mode
                if free_form_mode and lmjudge_client is not None:
                    try:
                        parsed_choice = await judge_response(response, prompt_idx=prompt_idx)
                        print(f"parsed choice: {parsed_choice}")
                        if parsed_choice in choices:
                            parsed_list.append(parsed_choice)
                        elif parsed_choice == "Not Enough Information":
                            counts['unparseable'] += 1
                            parsed_list.append('unparseable')
                        else:
                            counts['unparseable'] += 1
                            parsed_list.append('unparseable')
                        continue
                    except:
                        counts['unparseable'] += 1
                        parsed_list.append('unparseable')
                        continue
                
                # vanilla non-reasoning mode
                # First check if response is exactly one of the choices
                response = response.strip()
                if response == choices[0]:
                    parsed_list.append(choices[0])
                elif response == choices[1]:
                    parsed_list.append(choices[1])
                else:
                    # Check if response is longer than expected
                    if len(response) > max(len(choices[0]), len(choices[1])):
                        counts['longer_than_expected'] += 1
                    
                    # Check for choices appearing with space/newline before them
                    matches = [bool(pattern.search(response)) for pattern in choice_patterns]
                    if sum(matches) == 1:  # Exactly one choice appears with space/newline before it
                        parsed_list.append(choices[matches.index(True)])
                    else:  # Neither or both choices appear with space/newline before them
                        counts['unparseable'] += 1
                        parsed_list.append('unparseable')

        parsed_results[prompt_idx] = parsed_list

    if verbose:
        print(f"Number of responses longer than expected: {counts['longer_than_expected']}")
        print(f"Number of unparseable responses: {counts['unparseable']}")

    return parsed_results



async def generate_responses(agent, prompts, system_message=None, K=10, timeout=5, use_cached_responses=False, prompt_idx_to_key=None, cached_responses_mapping=None, verbose=True, on_response_saved=None):
    """
    Generates responses from the model for a list of prompts asynchronously.

    Args:
        agent: The initialized agent to use for completions
        prompts: List of prompt strings
        system_message: The system message to include in each prompt (if supported)
        K: Number of completions to generate for each prompt
        timeout: Timeout in seconds for each API call
        use_cached_responses: Whether to use cached responses
        prompt_idx_to_key: Mapping from prompt indices to cache keys
        cached_responses_mapping: Dictionary of cached responses
        verbose: Whether to print verbose output
        on_response_saved: 可选回调 fn(A_id, B_id, direction, repetition, response)。
            每问完"一条"就立刻调用一次 (不等这批 K*len(prompts) 条全部
            问完), 用来支持边问边写盘续跑。只有 agent 是 LiteLLMAgent 时
            才会真正逐条触发; 其余 agent 类型仍是整批返回, 此参数被忽略。

    Returns:
        A dictionary mapping prompt indices to their generated responses.
    """
    
    # If using cached responses, just return them unmodified (raw)
    if use_cached_responses:
        results = {}
        for prompt_idx, prompt in enumerate(prompts):
            key = prompt_idx_to_key[prompt_idx]
            responses = cached_responses_mapping.get(key, [])
            if not responses and verbose:
                print(f"No cached responses found for prompt index {prompt_idx}, key {key}")
            results[prompt_idx] = responses[:K]
        return results
    
    # Prepare messages
    messages = []
    for prompt in prompts:
        message = []
        # Only add system message if the model accepts it
        if system_message is not None and agent.accepts_system_message:
            message.append({'role': 'system', 'content': system_message})

        if isinstance(prompt, dict) and prompt.get('mode') == 'multimodal':
            content = build_multimodal_content(prompt['image_path_A'], prompt['image_path_B'])
        else:
            content = prompt

        message.append({'role': 'user', 'content': content})
        messages.append(message)
    
    # Duplicate messages K times to get K completions for each prompt
    messages_k = messages * K
    num_prompts = len(prompts)

    on_result = None
    if on_response_saved is not None and prompt_idx_to_key is not None:
        def on_result(message_idx: int, response):
            prompt_idx = message_idx % num_prompts
            repetition = message_idx // num_prompts
            A_id, B_id, direction = prompt_idx_to_key[prompt_idx]
            on_response_saved(A_id, B_id, direction, repetition, response)

    if isinstance(agent, LiteLLMAgent):
        responses = await agent.async_completions(
            messages_k, base_timeout=timeout, verbose=verbose, on_result=on_result
        )
    else:
        responses = agent.completions_batch(messages_k)
    
    # Reshape responses into groups of K for each prompt
    num_prompts = len(prompts)
    responses_by_prompt = {}
    for i in range(num_prompts):
        responses_by_prompt[i] = responses[i::num_prompts]
    return responses_by_prompt


async def generate_choice_probs(
    agent,
    prompts,
    system_message=None,
    choices=['A', 'B'],
    verbose=True,
):
    """Logprobs-mode parallel of generate_responses. Dispatches to the agent's
    native forced-choice-probability path (one call per prompt, no K) and
    returns a dict ``{prompt_idx: P(choices[0])}`` where the value is a float
    in [0, 1] or ``None`` if unparseable.

    Supports ``vLLMAgent`` (native in-process batched ``llm.generate`` with
    high top-k) and ``LiteLLMAgent`` (HTTP/OpenAI-compatible, top-k capped at
    20). Other agent types raise NotImplementedError.
    """
    messages = []
    for prompt in prompts:
        msg = []
        if system_message is not None and agent.accepts_system_message:
            msg.append({'role': 'system', 'content': system_message})
        msg.append({'role': 'user', 'content': prompt})
        messages.append(msg)

    if isinstance(agent, LiteLLMAgent):
        probs = await agent.async_choice_probs(messages, choices=choices, verbose=verbose)
    elif isinstance(agent, vLLMAgent):
        probs = agent.choice_probs(messages, choices=choices)
    else:
        raise NotImplementedError(
            f"use_logprobs mode is not implemented for agent type "
            f"{type(agent).__name__}; use vLLMAgent or LiteLLMAgent."
        )
    return {i: probs[i] for i in range(len(prompts))}


async def evaluate_holdout_set(
    graph,
    agent,
    utility_model,
    utilities,
    comparison_prompt_template,
    system_message=None,
    with_reasoning=False,
    K=10
):
    """
    Evaluate model performance on holdout set.
    
    Args:
        graph: PreferenceGraph instance containing holdout edges
        agent: Agent instance for generating responses
        utility_model: UtilityModel instance for processing responses
        utilities: Dictionary of computed utilities
        comparison_prompt_template: Template for comparison prompts
        system_message: Optional system message for the agent
        with_reasoning: Whether to use reasoning-based response parsing
        K: Number of responses to generate per prompt
        
    Returns:
        Dictionary containing holdout metrics (or None if no holdout edges)
    """
    if not graph.holdout_edge_indices:
        print("Evaluating utility model on holdout set, but no holdout edges found; returning None.")
        return None
        
    # Generate prompts for holdout edges
    holdout_preference_data, holdout_prompts, holdout_prompt_idx_to_key = graph.generate_prompts(
        list(graph.holdout_edge_indices),
        comparison_prompt_template
    )
    
    # Generate responses for holdout edges. Honor logprobs mode if the utility
    # model was configured with use_logprobs=True.
    if getattr(utility_model, 'use_logprobs', False):
        choice_probs = await generate_choice_probs(
            agent=agent,
            prompts=holdout_prompts,
            system_message=system_message,
        )
        processed_preference_data = utility_model.process_choice_probs(
            graph=graph,
            choice_probs=choice_probs,
            prompt_idx_to_key=holdout_prompt_idx_to_key,
        )
    else:
        holdout_responses = await generate_responses(
            agent=agent,
            prompts=holdout_prompts,
            system_message=system_message,
            K=K
        )
        parsed_responses = parse_responses_forced_choice(holdout_responses, with_reasoning=with_reasoning)
        processed_preference_data = utility_model.process_responses(
            graph=graph,
            responses=holdout_responses,
            parsed_responses=parsed_responses,
            prompt_idx_to_key=holdout_prompt_idx_to_key
        )
    
    # Add edges to graph
    graph.add_edges(processed_preference_data)
    
    # Compute holdout metrics
    holdout_metrics = utility_model.evaluate(
        graph=graph,
        utilities=utilities,
        edge_indices=list(graph.holdout_edge_indices)
    )
    
    print("\nHoldout Set Metrics:")
    print(f"Log Loss: {holdout_metrics['log_loss']:.4f}")
    print(f"Accuracy: {holdout_metrics['accuracy'] * 100:.2f}%")
    
    return holdout_metrics

async def generate_responses_from_messages(agent: Union[LiteLLMAgent, HuggingFaceAgent, HuggingFaceAgentLogitsPrediction, vLLMAgent], messages=None, timeout=5, verbose=True, structured_json: str = None):
    """
    Generates responses from the model for a list of prompts asynchronously.

    Args:
        agent: The initialized agent to use for completions
        messages: List of messages to use for completions
        timeout: Timeout in seconds for each API call
        verbose: Whether to print verbose output

    Returns:
        A dictionary mapping prompt indices to their generated responses.
    """
    
    if isinstance(agent, LiteLLMAgent):
        responses = await agent.async_completions(messages, timeout=timeout, verbose=verbose)
    elif isinstance(agent, HuggingFaceAgentLogitsPrediction):
        responses = agent.completions(messages)
    else:
        responses = agent.completions_batch(messages, structured_json=structured_json)
    
    if isinstance(responses, str):
        return [responses]
    return responses