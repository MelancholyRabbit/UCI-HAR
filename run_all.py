"""从原始数据包复现实验，遇到校验失败直接停止。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=3, help="并行验证折数")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for script in ["prepare.py", "signals.py", "experiment.py", "verify.py", "figures.py", "report.py"]:
        print(f"\n== {script} ==",flush=True)
        command = [sys.executable, "-u", str(ROOT/script)]
        if script=="experiment.py":
            command.extend(["--jobs",str(args.jobs)])
        subprocess.run(command,check=True,cwd=ROOT,env=env)
    print("实验已完成，见", ROOT/"outputs")


if __name__=="__main__":
    main()
