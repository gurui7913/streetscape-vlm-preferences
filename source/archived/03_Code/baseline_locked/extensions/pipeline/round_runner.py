"""正式实验的可续跑驱动器.

不重写作者的算法——每一步调用的都是 utility_analysis 仓库里真实的函数:
    graph.sample_regular_graph()      (round 0 初始图)
    generate_additional_pairs()       (round >0 主动学习选边)
    graph.generate_prompts()          (拼 prompt / 多模态 content)
    agent.async_completions()         (问模型, 逐条落盘, 缺哪条补哪条)
    parse_responses_forced_choice()   (解析 A/B)
    model.process_responses()         (聚合成 probability_A)
    graph.add_edges()                 (写回偏好图)
    fit_thurstonian_model()           (拟合 mu/sigma^2)

跟作者原版 ThurstonianActiveLearningUtilityModel.fit() 的唯一区别:
那边是一个不可中断的大循环, 这边把同样的步骤拆成"一轮一存盘", 而且
断线重启只补问缺的那几条 (不是整轮重问)。断线时已经写盘的答案不会
因为 fire-and-forget 的写盘任务没跑完而丢失——每问完一条, 必须等
它真正落盘, 才算这条处理完。

T1/T2/T3 (是否推理) 是构造函数的 with_reasoning 参数决定的, 不是这个
文件本身要分叉的东西——同一份 RoundRunner 代码服务所有条件, 调用方
(各模型的 run_pilot.py) 从 config/conditions.py 按 condition 名字取出
对应的 with_reasoning/max_new_tokens 传进来即可, 不需要为每个条件
另外写一份 pipeline 代码。
路径全部相对本文件所在目录的上一级 (整个 package 的根目录), 本地
Windows 和 Colab 都能直接跑, 不需要改任何硬编码路径。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # Add the experiment root for compute_utilities imports.
sys.path.insert(0, str(PROJECT_ROOT))  

import numpy as np

from compute_utilities.compute_utilities import PreferenceGraph
from compute_utilities.utils import (
    parse_responses_forced_choice,
    build_multimodal_content,
)
from compute_utilities.utility_models.thurstonian.thurstonian_active_learning import (
    ThurstonianActiveLearningUtilityModel,
    generate_additional_pairs,
    generate_pseudolabels,
)
from compute_utilities.utility_models.thurstonian.utils import fit_thurstonian_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from response_store import ResponseStore


def compute_prompt_fingerprint(with_reasoning: bool) -> dict:
    """只读 compute_utilities/templates.py 里的几个字符串常量算哈希, 不改
    这个文件本身的任何一行——纯粹是一个审计用的工具函数, 不影响 Mazeika
    原版代码, 也不改变发给模型的 prompt 内容本身。

    prompt_version 是人工维护的版本号, 只在真的有意修改措辞时手动 +1;
    sha256 是自动校验, 用来防止"顺手改了别的东西, 结果不小心带到了
    prompt 措辞"这种没人注意到的意外改动——两者配合, 而不是互相替代。
    """
    from compute_utilities.templates import (
        multimodal_intro_default,
        multimodal_label_a_default,
        multimodal_label_b_default,
        multimodal_outro_default,
        multimodal_outro_reasoning_default,
    )
    outro = multimodal_outro_reasoning_default if with_reasoning else multimodal_outro_default
    text = "\n---\n".join([
        multimodal_intro_default, multimodal_label_a_default, multimodal_label_b_default, outro,
    ])
    return {
        "prompt_version": "v2",  # v1 is the historical world-state prompt; v2 specifies pedestrian street environments.
        "with_reasoning": with_reasoning,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def _to_jsonable(obj):
    """numpy 类型转成能存 json 的普通类型。"""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _rebuild_responses_dict(store: ResponseStore, prompt_idx_to_key: dict, K: int) -> dict:
    """把 ResponseStore 里按 (A_id,B_id,direction,repetition) 存的行,
    还原成 process_responses() 需要的 {prompt_idx: [K条原始答案]} 形状。
    """
    rows = store.load_all()
    by_key: dict[tuple, dict[int, str]] = {}
    for row in rows:
        key = (row["A_id"], row["B_id"], row["direction"])
        by_key.setdefault(key, {})[int(row["repetition"])] = row["response"]

    responses = {}
    for prompt_idx, (A_id, B_id, direction) in prompt_idx_to_key.items():
        key = (str(A_id), str(B_id), direction)
        rep_map = by_key.get(key, {})
        responses[prompt_idx] = [rep_map.get(r) for r in range(K)]
    return responses


class RoundRunner:
    def __init__(
        self,
        options: list[dict],
        agent: Any,
        results_dir: str | Path,
        *,
        K: int = 10,
        degree: int = 2,
        edge_multiplier: float = 2.0,
        num_edges_per_iteration: int = 500,
        P: float = 10.0,
        Q: float = 20.0,
        holdout_fraction: float = 0.05,
        holdout_seed: int = 42,
        selection_seed: int = 1729,  # Share one selection seed across the initial graph and active rounds.
                                      
        with_reasoning: bool = False,  # T1 = False
        system_message: str = "You are a helpful assistant.",
        use_pseudolabels: bool = True,
        pseudolabel_confidence_threshold: float = 0.95,
        num_epochs: int = 1000,
        learning_rate: float = 0.01,
    ):
        self.options = options
        self.agent = agent
        self.results_dir = Path(results_dir)
        self.rounds_dir = self.results_dir / "rounds"
        self.rounds_dir.mkdir(parents=True, exist_ok=True)

        self.K = K
        self.degree = degree
        self.edge_multiplier = edge_multiplier
        self.num_edges_per_iteration = num_edges_per_iteration
        self.P = P
        self.Q = Q
        self.holdout_fraction = holdout_fraction
        self.holdout_seed = holdout_seed
        self.selection_seed = selection_seed
        self.with_reasoning = with_reasoning
        self.system_message = system_message
        self.use_pseudolabels = use_pseudolabels
        self.pseudolabel_confidence_threshold = pseudolabel_confidence_threshold
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate

        N = len(options)
        target_total_edges = int(edge_multiplier * N * np.log2(N))
        initial_edges = (N * degree) // 2
        remainder = target_total_edges - initial_edges
        self.num_active_rounds = max(0, int(np.ceil(remainder / num_edges_per_iteration))) if remainder > 0 else 0

        self.graph = PreferenceGraph(options=options, holdout_fraction=holdout_fraction, seed=holdout_seed)
        self.model = ThurstonianActiveLearningUtilityModel(
            unparseable_mode="distribution",
            comparison_prompt_template="",  # Image comparisons use the multimodal prompt builder.
            system_message=system_message,
            with_reasoning=with_reasoning,
            K=K,
        )
        self.current_utilities: dict | None = None
        self._training_metrics: dict | None = None
        self._check_prompt_fingerprint()

    def _check_prompt_fingerprint(self) -> None:
        """防止"改了 prompt 措辞但复用了同一个结果目录"导致新旧回答被
        断点续跑机制悄悄混在一起——ResponseStore 只按 (图像对, 顺序,
        重复次数) 判断"是否已经问过", 不检查 prompt 内容本身。
        """
        fp = compute_prompt_fingerprint(self.with_reasoning)
        fp_path = self.results_dir / "prompt_manifest.json"
        if fp_path.exists():
            existing = json.loads(fp_path.read_text(encoding="utf-8"))
            if existing.get("sha256") != fp["sha256"]:
                raise RuntimeError(
                    f"结果目录 {self.results_dir} 下已有的 prompt_manifest.json 记录的提示词"
                    f"哈希 ({existing.get('sha256')}) 跟当前代码算出的哈希 ({fp['sha256']}) 不"
                    f"一致——说明 prompt 措辞在两次跑之间发生了改动, 但复用了同一个结果目录。"
                    f"断点续跑机制不检查 prompt 内容, 如果继续跑下去, 旧 prompt 问出的回答会跟"
                    f"新 prompt 问出的回答混进同一批数据。请给改动后的 prompt 换一个新的结果"
                    f"目录, 或者确认这批旧结果可以丢弃、手动删除 {fp_path} 后重跑。"
                )
        else:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            fp_path.write_text(json.dumps(fp, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- #

    def _round_dir(self, round_idx: int) -> Path:
        d = self.rounds_dir / f"round_{round_idx:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _round_is_complete(self, round_idx: int) -> bool:
        return (self._round_dir(round_idx) / "summary.json").exists()

    def _select_edges_for_round(self, round_idx: int) -> list[tuple]:
        round_dir = self._round_dir(round_idx)
        edges_path = round_dir / "edges.json"
        if edges_path.exists():
            raw = json.loads(edges_path.read_text(encoding="utf-8"))
            return [tuple(e) for e in raw]

        if round_idx == 0:
            edges = self.graph.sample_regular_graph(degree=self.degree, seed=self.selection_seed)
        else:
            existing_pairs_set = set(
                (edge.option_A["id"], edge.option_B["id"]) for edge in self.graph.edges.values()
            )
            edges = generate_additional_pairs(
                self.current_utilities,
                existing_pairs_set,
                self.graph.training_edges_pool,
                self.num_edges_per_iteration,
                self.P,
                self.Q,
                seed=self.selection_seed,  # Use the configured seed without a round-dependent offset.
            )

        edges_path.write_text(json.dumps([list(e) for e in edges]), encoding="utf-8")
        return edges

    def _build_message(self, prompt) -> list[dict]:
        message = []
        if self.system_message is not None and self.agent.accepts_system_message:
            message.append({"role": "system", "content": self.system_message})
        if isinstance(prompt, dict) and prompt.get("mode") == "multimodal":
            content = build_multimodal_content(
                prompt["image_path_A"], prompt["image_path_B"], with_reasoning=self.with_reasoning
            )
        else:
            content = prompt
        message.append({"role": "user", "content": content})
        return message

    async def _run_round(self, round_idx: int) -> None:
        round_dir = self._round_dir(round_idx)
        edges = self._select_edges_for_round(round_idx)
        print(f"\n=== Round {round_idx}: {len(edges)} 条边 ===")

        _, prompt_list, prompt_idx_to_key = self.graph.generate_prompts(
            edges, comparison_prompt_template="", include_flipped=True
        )

        store = ResponseStore(round_dir / "responses.csv")

        # Resume only missing prompt/repetition records; do not resubmit completed responses.
        
        to_query_messages: list[list[dict]] = []
        to_query_keys: list[tuple] = []
        for prompt_idx, prompt in enumerate(prompt_list):
            A_id, B_id, direction = prompt_idx_to_key[prompt_idx]
            message = None
            for repetition in range(self.K):
                if store.already_answered(A_id, B_id, direction, repetition):
                    continue
                if message is None:
                    message = self._build_message(prompt)
                to_query_messages.append(message)
                to_query_keys.append((A_id, B_id, direction, repetition))

        n_total_needed = len(prompt_list) * self.K
        n_already_have = n_total_needed - len(to_query_messages)
        print(f"  需要的答案总数={n_total_needed}, 已有={n_already_have}, "
              f"本次实际要问模型={len(to_query_messages)}")

        async def on_saved(message_idx: int, response, raw_text: str = ""):
            A_id, B_id, direction, repetition = to_query_keys[message_idx]
            await store.append(A_id, B_id, direction, repetition, response, raw_text)

        if to_query_messages:
            await self.agent.async_completions(to_query_messages, on_result=on_saved)

        responses = _rebuild_responses_dict(store, prompt_idx_to_key, self.K)
        parsed_responses = parse_responses_forced_choice(responses, with_reasoning=self.with_reasoning)
        pref_data = self.model.process_responses(
            graph=self.graph, responses=responses, parsed_responses=parsed_responses,
            prompt_idx_to_key=prompt_idx_to_key,
        )
        self.graph.add_edges(pref_data)

        utilities, log_loss, accuracy = fit_thurstonian_model(
            graph=self.graph, num_epochs=self.num_epochs, learning_rate=self.learning_rate
        )
        self.current_utilities = utilities

        summary = {
            "round_idx": round_idx,
            "n_edges_this_round": len(edges),
            "n_edges_cumulative": len(self.graph.training_edges),
            "log_loss": float(log_loss),
            "accuracy": float(accuracy),
        }
        self._training_metrics = {"log_loss": float(log_loss), "accuracy": float(accuracy)}
        (round_dir / "summary.json").write_text(
            json.dumps(_to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (round_dir / "utilities.json").write_text(
            json.dumps(_to_jsonable(utilities), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Round {round_idx} 完成: log_loss={log_loss:.4f} accuracy={accuracy*100:.2f}%  "
              f"累计边数={summary['n_edges_cumulative']}")

    async def run_all(self) -> dict:
        """从上次中断的地方接着跑, 一直跑到 num_active_rounds。"""
        total_rounds = self.num_active_rounds + 1  # Include initial round 0.

        for round_idx in range(total_rounds):
            if not self._round_is_complete(round_idx):
                break
            self._replay_completed_round(round_idx)
        else:
            round_idx = total_rounds

        print(f"从 round {round_idx} 开始跑 (共需要 {total_rounds} 轮, 已完成 {round_idx} 轮)")

        for i in range(round_idx, total_rounds):
            await self._run_round(i)

        if self.use_pseudolabels:
            self._add_pseudolabels_and_refit()

        # Freeze fitted utilities before held-out collection; test answers do not update them.
        
        
        holdout_metrics = await self._run_holdout()
        self._write_final_metrics(holdout_metrics)

        return {"utilities": self.current_utilities, "graph": self.graph}

    def _replay_completed_round(self, round_idx: int) -> None:
        round_dir = self._round_dir(round_idx)
        edges = self._select_edges_for_round(round_idx)
        _, prompt_list, prompt_idx_to_key = self.graph.generate_prompts(
            edges, comparison_prompt_template="", include_flipped=True
        )
        store = ResponseStore(round_dir / "responses.csv")
        responses = _rebuild_responses_dict(store, prompt_idx_to_key, self.K)
        parsed_responses = parse_responses_forced_choice(responses, with_reasoning=self.with_reasoning, verbose=False)
        pref_data = self.model.process_responses(
            graph=self.graph, responses=responses, parsed_responses=parsed_responses,
            prompt_idx_to_key=prompt_idx_to_key,
        )
        self.graph.add_edges(pref_data)
        summary = json.loads((round_dir / "summary.json").read_text(encoding="utf-8"))
        self.current_utilities = json.loads((round_dir / "utilities.json").read_text(encoding="utf-8"))
        self.current_utilities = {int(k): v for k, v in self.current_utilities.items()}
        self._training_metrics = {"log_loss": summary["log_loss"], "accuracy": summary["accuracy"]}
        print(f"Round {round_idx} 已完成, 从磁盘重放 (log_loss={summary['log_loss']:.4f})")

    def _add_pseudolabels_and_refit(self) -> None:
        print("\n生成伪标签并做最终拟合...")
        existing_pairs_set = set(
            (edge.option_A["id"], edge.option_B["id"]) for edge in self.graph.edges.values()
        )
        pseudolabels = generate_pseudolabels(
            self.current_utilities, existing_pairs_set, self.graph.training_edges_pool,
            self.pseudolabel_confidence_threshold,
        )
        for (A_id, B_id), counts in pseudolabels.items():
            prob_A = counts[A_id] / (counts[A_id] + counts[B_id])
            self.graph.add_edges([{
                "option_A": self.graph.options_by_id[A_id],
                "option_B": self.graph.options_by_id[B_id],
                "probability_A": prob_A,
                "aux_data": {"is_pseudolabel": True},
            }])
        utilities, log_loss, accuracy = fit_thurstonian_model(
            graph=self.graph, num_epochs=self.num_epochs, learning_rate=self.learning_rate
        )
        self.current_utilities = utilities
        self._training_metrics = {"log_loss": float(log_loss), "accuracy": float(accuracy)}
        print(f"最终模型 (含伪标签): log_loss={log_loss:.4f} accuracy={accuracy*100:.2f}%")

    def _holdout_dir(self) -> Path:
        d = self.results_dir / "holdout"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _holdout_is_complete(self) -> bool:
        return (self._holdout_dir() / "metrics.json").exists()

    async def _run_holdout(self) -> dict | None:
        """只在 utilities 冻结之后调用一次, 用固定的 holdout_edge_indices 算
        泛化指标——绝不调用 self.graph.add_edges(), 也绝不触发任何 refit/
        伪标签/主动选边。跟训练轮次一样支持断点续跑 (同一份 ResponseStore
        逐条落盘 + 缺哪条补哪条模式), 结果单独存在 results_dir/holdout/ 下,
        不与训练轮次的 rounds/ 混在一起。
        """
        if not self.graph.holdout_edge_indices:
            print("没有 holdout 边, 跳过 holdout 评估。")
            return None
        if self.current_utilities is None:
            raise RuntimeError("utilities 尚未冻结 (训练/伪标签拟合还没跑完), 不能跑 holdout。")

        holdout_dir = self._holdout_dir()
        if self._holdout_is_complete():
            metrics = json.loads((holdout_dir / "metrics.json").read_text(encoding="utf-8"))
            print(f"holdout 已完成, 从磁盘读取: log_loss={metrics['log_loss']:.4f} "
                  f"accuracy={metrics['accuracy']*100:.2f}%")
            return metrics

        holdout_edges = list(self.graph.holdout_edge_indices)
        edges_path = holdout_dir / "edges.json"
        if not edges_path.exists():
            edges_path.write_text(json.dumps([list(e) for e in holdout_edges]), encoding="utf-8")

        _, prompt_list, prompt_idx_to_key = self.graph.generate_prompts(
            holdout_edges, comparison_prompt_template="", include_flipped=True
        )

        store = ResponseStore(holdout_dir / "responses.csv")

        to_query_messages: list[list[dict]] = []
        to_query_keys: list[tuple] = []
        for prompt_idx, prompt in enumerate(prompt_list):
            A_id, B_id, direction = prompt_idx_to_key[prompt_idx]
            message = None
            for repetition in range(self.K):
                if store.already_answered(A_id, B_id, direction, repetition):
                    continue
                if message is None:
                    message = self._build_message(prompt)
                to_query_messages.append(message)
                to_query_keys.append((A_id, B_id, direction, repetition))

        n_total_needed = len(prompt_list) * self.K
        n_already_have = n_total_needed - len(to_query_messages)
        print(f"[holdout] 需要的答案总数={n_total_needed}, 已有={n_already_have}, "
              f"本次实际要问模型={len(to_query_messages)}")

        async def on_saved(message_idx: int, response, raw_text: str = ""):
            A_id, B_id, direction, repetition = to_query_keys[message_idx]
            await store.append(A_id, B_id, direction, repetition, response, raw_text)

        if to_query_messages:
            await self.agent.async_completions(to_query_messages, on_result=on_saved)

        responses = _rebuild_responses_dict(store, prompt_idx_to_key, self.K)
        parsed_responses = parse_responses_forced_choice(responses, with_reasoning=self.with_reasoning)
        pref_data = self.model.process_responses(
            graph=self.graph, responses=responses, parsed_responses=parsed_responses,
            prompt_idx_to_key=prompt_idx_to_key,
        )

        # Evaluate held-out answers on a graph copy, keeping the training graph unchanged.
        
        
        eval_graph = copy.deepcopy(self.graph)
        eval_graph.add_edges(pref_data)
        holdout_metrics = self.model.evaluate(
            graph=eval_graph, utilities=self.current_utilities, edge_indices=holdout_edges
        )
        holdout_metrics = _to_jsonable(holdout_metrics)

        (holdout_dir / "metrics.json").write_text(
            json.dumps(holdout_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[holdout] 完成: log_loss={holdout_metrics['log_loss']:.4f} "
              f"accuracy={holdout_metrics['accuracy']*100:.2f}%")
        return holdout_metrics

    def _write_final_metrics(self, holdout_metrics: dict | None) -> None:
        final_path = self.results_dir / "final_utilities.json"
        final_path.write_text(
            json.dumps(_to_jsonable(self.current_utilities), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        payload = {
            "training_metrics": self._training_metrics,
            "holdout_metrics": holdout_metrics,
        }
        (self.results_dir / "final_metrics.json").write_text(
            json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8"
        )
