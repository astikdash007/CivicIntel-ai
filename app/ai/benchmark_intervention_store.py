"""
CivicIntel — Benchmark Intervention Store
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.models.intervention import BenchmarkIntervention


DEFAULT_INTERVENTION_PATH = Path(
    "data/benchmark/benchmark_interventions_v1.json"
)


class BenchmarkInterventionStore:

    def __init__(
        self,
        path: str | Path = DEFAULT_INTERVENTION_PATH,
    ) -> None:

        self.path = Path(path)
        self._cache: Optional[list[BenchmarkIntervention]] = None

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.path.exists():
            self.path.write_text(
                "[]",
                encoding="utf-8",
            )

    def load(self) -> list[BenchmarkIntervention]:

        if self._cache is not None:
            return self._cache

        raw = json.loads(
            self.path.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(raw, list):
            raise ValueError(
                "Intervention database must contain a JSON list."
            )

        self._cache = [
            BenchmarkIntervention.model_validate(item)
            for item in raw
        ]
        return self._cache

    def save(
        self,
        interventions: list[BenchmarkIntervention],
    ) -> None:

        payload = [
            item.model_dump(
                mode="json"
            )
            for item in interventions
        ]

        temporary = self.path.with_suffix(
            ".tmp"
        )

        temporary.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        temporary.replace(
            self.path
        )
        self._cache = interventions

    def add(
        self,
        intervention: BenchmarkIntervention,
    ) -> None:

        interventions = self.load()

        if any(
            item.intervention_id
            == intervention.intervention_id
            for item in interventions
        ):
            raise ValueError(
                "Duplicate intervention ID: "
                f"{intervention.intervention_id}"
            )

        interventions.append(
            intervention
        )

        self.save(
            interventions
        )

    def count(self) -> int:
        return len(
            self.load()
        )