"""Incremental append-only response storage for resumable collection."""

from __future__ import annotations

import asyncio
import csv
import os
from pathlib import Path
from typing import Any


CSV_COLUMNS = ["A_id", "B_id", "direction", "repetition", "response", "raw_text"]


class ResponseStore:
    """Append-only CSV response storage with idempotent request identities."""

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
        """Append one completed response and flush it before marking the request as saved."""
        key = (str(A_id), str(B_id), direction, repetition)
        async with self._lock:
            if key in self._existing:
                return
            safe_raw_text = str(raw_text).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([A_id, B_id, direction, repetition, response, safe_raw_text])
            self._existing.add(key)

    def load_all(self) -> list[dict]:
        """Read all stored responses from the CSV file."""
        rows = []
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["repetition"] = int(row["repetition"])
                rows.append(row)
        return rows

    def count(self) -> int:
        return len(self._existing)
