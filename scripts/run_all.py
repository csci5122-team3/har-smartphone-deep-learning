"""Run the whole pipeline (steps 1-5) in order. Full run ≈ 1-1.5 h on a T4 GPU; much longer on CPU.

Run:  python scripts/run_all.py            # everything
      python scripts/run_all.py 3 4 5      # only some steps
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = {"1": "01_prepare_data.py", "2": "02_round1_validation.py", "3": "03_round2_cv.py",
         "4": "04_experiments.py", "5": "05_export_results.py"}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(STEPS)
    for k in chosen:
        t0 = time.time()
        print(f"\n{'=' * 70}\nSTEP {k}: {STEPS[k]}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, str(HERE / STEPS[k])], check=True)
        print(f"step {k} finished in {time.time() - t0:.0f}s", flush=True)
