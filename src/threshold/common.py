"""Shared helpers: parameter loading, data loading, and pipe-delimited tables."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import pandas as pd
import yaml

NOT_AVAILABLE = "not available.\n"


def load_params(path: str = "configs/threshold/params.yaml") -> dict:
    with open(path, "r") as f:
        params = yaml.safe_load(f)
    # One artifacts folder per experiment (hpg/exp_*.sh exports THRESHOLD_ARTIFACTS_DIR)
    if os.environ.get("THRESHOLD_ARTIFACTS_DIR"):
        params["artifacts_dir"] = os.environ["THRESHOLD_ARTIFACTS_DIR"]
    return params


def write_table(df: pd.DataFrame, path: str) -> None:
    """Write a table with every field quoted and fields separated by pipes."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, sep="|", index=False, quoting=csv.QUOTE_ALL)


def read_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="|", quoting=csv.QUOTE_ALL)


@dataclass
class PatientRecord:
    patient_id: str
    history: str
    label: str
    test_results: dict[str, str]  # original test name -> result string (as the agent sees it)

    def available_tests(self) -> list[str]:
        return [t for t, v in self.test_results.items() if isinstance(v, str) and v != NOT_AVAILABLE]


def load_split(params: dict, split: str) -> tuple[list[PatientRecord], dict[str, list[str]]]:
    """Load a split through LA-CDM's own dataset class, so strings match the environment exactly.

    Returns the records and, per lab test, the analyte names that can appear in its result string.
    """
    from src.dataset.mimic_cdm_dataset import MIMICCDMDataset

    d = params["data"]
    files = {"train": d["train_data_file"], "val": d["val_data_file"], "test": d["test_data_file"]}
    ds = MIMICCDMDataset(
        data_file=files[split],
        lab_test_mapping_file=d["lab_test_mapping_file"],
        lab_tests=d["lab_tests"],
        imaging_tests=d["imaging_tests"],
        other_tests=d["other_tests"],
    )
    records = []
    for i in range(len(ds)):
        item = ds[i]
        records.append(PatientRecord(
            patient_id=str(item["patient_id"]),
            history=str(item["patient_history"]),
            label=str(item["condition"]).lower(),
            test_results={k: (v if isinstance(v, str) else NOT_AVAILABLE) for k, v in item["test_results"].items()},
        ))
    analytes = {t: sorted({ds.id_to_name[i] for i in ds.test_ids[t]}) for t in d["lab_tests"]}
    return records, analytes


def all_tests(params: dict) -> list[str]:
    d = params["data"]
    return list(d["lab_tests"]) + list(d["imaging_tests"]) + list(d["other_tests"])


def text_tests(params: dict) -> list[str]:
    d = params["data"]
    return list(d["imaging_tests"]) + list(d["other_tests"])
