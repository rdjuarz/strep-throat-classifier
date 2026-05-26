"""
Run all EDA scripts and generate the complete exploratory analysis report.

Executes each EDA module in sequence and summarizes the generated figures.
This is the single entry point for producing all EDA outputs -- run it once
after prepare_data.py to populate results/figures/ with all analysis plots.

Scripts run in order:
1. dataset_overview.py -- class balance, image sizes, sample grid, symptoms
2. color_analysis.py -- LAB/HSV distributions by class
3. feature_distributions.py -- v2/v4 feature histograms, correlation matrix
"""
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "eda/dataset_overview.py",
    "eda/color_analysis.py",
    "eda/feature_distributions.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n{'='*60}")
        print(f"Running: {script}")
        print(f"{'='*60}")
        result = subprocess.run([sys.executable, script], capture_output=False)
        if result.returncode != 0:
            print(f"WARNING: {script} exited with code {result.returncode}")

    figures = list(Path("/app/results/figures").glob("*.png"))
    print(f"\n{'='*60}")
    print(f"EDA COMPLETE -- {len(figures)} figures generated")
    print(f"{'='*60}")
    for f in sorted(figures):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
