"""逐条落盘的答案存储层.

对应决定: "每问出来一次结果就写进 CSV, 不等一批问完"。这是整个可续跑
方案的地基——上层 (round_runner.py) 完全不需要关心"断线了怎么办",
只需要在每轮开始前调 already_answered() 看哪些请求已经有答案, 跳过
它们, 只补问剩下的。

用 asyncio.Lock 保证并发写不会把两行内容拼到一起 (多个请求几乎同时
answered 时会同时想写盘)。
"""

from __future__ import annotations

import asyncio
import csv
import os
from pathlib import Path
from typing import Any


CSV_COLUMNS = ["A_id", "B_id", "direction", "repetition", "response", "raw_text"]


class ResponseStore:
    """一个 round 的答案写在一个 CSV 文件里, 追加写, 从不覆盖。"""

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._existing: set[tuple] = set()
        self._load_existing()
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def _load_existing(self) -> None:
        if not self.csv_path.exists():
            return
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["A_id"], row["B_id"], row["direction"], int(row["repetition"]))
                self._existing.add(key)

    def already_answered(self, A_id, B_id, direction: str, repetition: int) -> bool:
        return (str(A_id), str(B_id), direction, repetition) in self._existing

    async def append(
        self, A_id, B_id, direction: str, repetition: int, response: Any, raw_text: str = ""
    ) -> None:
        """线程/协程安全地追加一行。同一个 key 重复调用会被忽略 (幂等),
        不会在文件里出现两条一样的记录, 也不会因为重试而覆盖已有答案。

        raw_text: 模型未经解析的原始输出 (审计/调试用, 不参与拟合——
        参与拟合的是 response 那一列已经解析好的 'A'/'B'/'unparseable')。
        换行符会被替换成空格, 避免破坏 CSV 的行结构。
        """
        key = (str(A_id), str(B_id), direction, repetition)
        async with self._lock:
            if key in self._existing:
                return
            safe_raw_text = str(raw_text).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([A_id, B_id, direction, repetition, response, safe_raw_text])
            self._existing.add(key)

    def load_all(self) -> list[dict]:
        """读出这个文件里现在的全部答案, 供拟合前重建 preference_data 用。"""
        rows = []
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["repetition"] = int(row["repetition"])
                rows.append(row)
        return rows

    def count(self) -> int:
        return len(self._existing)
