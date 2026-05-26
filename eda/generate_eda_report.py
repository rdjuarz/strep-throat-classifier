"""Run all EDA scripts and generate complete report."""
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
    print(f"EDA COMPLETE — {len(figures)} figures generated")
    print(f"{'='*60}")
    for f in sorted(figures):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
