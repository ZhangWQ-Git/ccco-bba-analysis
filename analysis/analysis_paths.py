"""Paths shared by the command-line analysis stages."""

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEMO_INPUT = ROOT / "demo_inputs/synthetic_analysis.csv"
INPUT = Path(os.environ.get("CCCO_BBA_INPUT", str(DEMO_INPUT))).resolve()
SYNTHETIC = INPUT == DEMO_INPUT.resolve()
OUTPUT = Path(os.environ.get("CCCO_BBA_OUTPUT", str(ROOT / "demo_outputs"))).resolve()
TECH = OUTPUT / "intermediate"
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"


def cohort_flow():
    """Load aggregate-only counts for the optional cohort flow figure."""
    path = os.environ.get("CCCO_BBA_COHORT_FLOW")
    if not path:
        return None
    keys = ("source_records", "source_person_groups", "quality_eligible",
            "medication_positive_excluded", "malignancy_additional_excluded",
            "included_patients", "men", "women")
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    counts = {key: values[key] for key in keys}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("Cohort flow entries must be nonnegative integer counts.")
    if (counts["included_patients"] != counts["men"] + counts["women"]
        or counts["included_patients"] != counts["quality_eligible"]
        - counts["medication_positive_excluded"] - counts["malignancy_additional_excluded"]):
        raise ValueError("Cohort flow totals do not reconcile.")
    return counts
