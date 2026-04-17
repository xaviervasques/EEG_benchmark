from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from moabb.datasets import Cho2017, PhysionetMI, Zhou2016


@dataclass(frozen=True)
class DatasetSpec:
    benchmark_name: str
    moabb_loader: Callable
    notes: str = ""


DATASET_SPECS = {
    "Cho2017": DatasetSpec(
        benchmark_name="Cho2017",
        moabb_loader=Cho2017,
        notes="Motor imagery dataset from Cho et al. 2017.",
    ),
    "PhysionetMotorImagery": DatasetSpec(
        benchmark_name="PhysionetMotorImagery",
        moabb_loader=lambda: PhysionetMI(imagined=True, executed=False),
        notes="Physionet MI. Consider excluding subject 88 if needed.",
    ),
    "Zhou2016": DatasetSpec(
        benchmark_name="Zhou2016",
        moabb_loader=Zhou2016,
        notes="Small dataset; treat downstream conclusions cautiously.",
    ),
}
