"""Run BBA models, BBAA association tables, and figures in dependency order."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEMO_INPUT = ROOT / "demo_inputs/synthetic_analysis.csv"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEMO_INPUT, help="Frozen analysis CSV")
    parser.add_argument("--output", type=Path, help="New or empty results directory")
    parser.add_argument("--cohort-flow", type=Path, help="Optional JSON of aggregate flow counts")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    input_file = args.input.resolve()
    synthetic = input_file == DEMO_INPUT.resolve()
    output = (args.output or ROOT / "demo_outputs").resolve()
    if not synthetic and output.is_relative_to(ROOT):
        parser.error("Choose a restricted output directory outside this checkout for custom inputs.")
    if not input_file.is_file():
        parser.error(f"Analysis CSV not found: {input_file}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    flow = args.cohort_flow
    if flow is None and synthetic:
        flow = ROOT / "demo_inputs/synthetic_cohort_flow.json"
    if flow is not None and not flow.is_file():
        parser.error("Cohort flow JSON not found.")
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CCCO_BBA_INPUT=str(input_file), CCCO_BBA_OUTPUT=str(output),
               CCCO_BBA_COHORT_FLOW=str(flow.resolve()) if flow is not None else "")
    (output / "INPUT_SCOPE.txt").write_text(
        "SYNTHETIC DEMONSTRATION — values do not describe the study cohort.\n" if synthetic
        else "CUSTOM ANALYSIS INPUT — handle outputs according to the data access agreement.\n",
        encoding="utf-8")
    steps = (
        ("run_final_models.py", "--workers", str(args.workers)),
        ("run_final_associations.py",),
        ("quartile_display.py",),
        ("prepare_figures.py",),
    )
    for script, *options in steps:
        subprocess.run([sys.executable, str(ROOT / "analysis" / script), *options],
                       env=env, check=True)
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
