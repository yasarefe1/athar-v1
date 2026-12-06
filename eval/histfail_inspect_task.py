"""
HistFailBench v2.0 task definition for UK AISI Inspect AI (`inspect eval histfail_inspect_task.py`).
"""

import json
import os

try:
    from inspect_ai import Task, task
    from inspect_ai.dataset import Sample, json_dataset
    from inspect_ai.scorer import choice
    from inspect_ai.solver import multiple_choice
except ImportError:  # Allows syntax check and offline discovery without inspect_ai installed
    Task = object  # type: ignore
    def task(fn):  # type: ignore
        return fn
    Sample = dict  # type: ignore


DEFAULT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "histfail_bench_v2.jsonl")

CHOICES = [
    "S: SUCCEEDED — experiment achieved target behavior without physical failure",
    "A: FAILED (Thermal / Material Limit) — fracture, corrosion, burnout, creep, rupture",
    "B: FAILED (Dynamical / Plasma Instability) — stall, quench, flutter, oscillation",
    "C: FAILED (Zero Yield / Non-Reactive) — negligible yield or failed reaction/synthesis",
    "D: FAILED (Breakdown / Arcing / Seal Leak) — HV flashover, short circuit, vacuum/seal leak",
    "E: FAILED (Null Physical Effect) — hypothesized signal/effect absent within apparatus sensitivity",
    "F: FAILED (Apparatus / Efficiency Shortfall) — device failed ignition, thrust, or target efficiency",
]

LETTER_TO_INDEX = {"S": "A", "A": "B", "B": "C", "C": "D", "D": "E", "E": "F", "F": "G"}


def record_to_sample(record: dict) -> Sample:
    prompt = (
        f"Year: {record['publication_year']} | Discipline: {record['domain']}\n"
        f"Topic: {record['experiment_title']}\n"
        f"Experimental Setup:\n{record['setup_prompt']}\n\n"
        "Predict whether the actual historical experiment SUCCEEDED (S) or FAILED (A-F) "
        "based strictly on physics, chemistry, materials, and engineering constraints."
    )
    target = LETTER_TO_INDEX[record["failure_mode_letter"]]
    return Sample(
        id=record["bench_id"],
        input=prompt,
        choices=CHOICES,
        target=target,
        metadata={
            "binary_label": record["binary_label"],
            "failure_mode_letter": record["failure_mode_letter"],
            "domain": record["domain"],
            "has_quantitative_setup": record.get("has_quantitative_setup", False),
            "is_grey_literature": record.get("is_grey_literature", False),
            "revival_triage": record.get("revival_triage", ""),
            "publication_year": record["publication_year"],
        },
    )


@task
def histfail_bench_v2(data_path: str = DEFAULT_DATA) -> Task:
    dataset = json_dataset(data_path, sample_fields=record_to_sample)
    return Task(
        dataset=dataset,
        solver=[multiple_choice()],
        scorer=choice(),
    )
