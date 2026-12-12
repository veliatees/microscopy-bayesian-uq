"""Bundle src/*.py into one self-contained Kaggle GPU script, run it, and download out/report.html."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SLUG = "microscopy-bayesian-uq-run"
POLL_SECONDS = 30
MAX_HOURS = 3
SRC_ORDER = ["src/data.py", "src/model.py", "src/uncertainty.py", "src/train_eval.py"]


def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle")
    cmd = [exe, *args] if exe else [sys.executable, "-m", "kaggle", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res.stdout


def get_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        return json.loads(cfg.read_text())["username"]
    name = input("Kaggle username (as in kaggle.com/<name>): ").strip()
    if not name:
        sys.exit("No Kaggle username provided.")
    return name


def build_bundle() -> str:
    """Combine src/data.py, model.py, uncertainty.py, train_eval.py into one standalone script."""
    chunks = ["# Auto-bundled from src/ for Kaggle GPU execution\n"]
    for rel in SRC_ORDER:
        text = (REPO / rel).read_text(encoding="utf-8")
        # Remove internal "from src.xxx import ..." blocks (both single-line and parenthesized multi-line)
        text = re.sub(r"^[ \t]*from src\.\w+ import \([\s\S]*?\)\n", "", text, flags=re.M)
        text = re.sub(r"^[ \t]*from src\.\w+ import [^\n]+\n", "", text, flags=re.M)
        chunks.append(f"\n# ==================== {rel} ====================\n" + text)
    return "\n".join(chunks)


def wait_for_kernel(kernel_id: str) -> None:
    start = time.time()
    while True:
        out = kaggle("kernels", "status", kernel_id)
        m = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', out)
        status = (m.group(1) if m else out.strip()).lower()
        print(f"[{datetime.now():%H:%M:%S}] {kernel_id} -> {status}", flush=True)
        if "complete" in status:
            return
        if "error" in status or "cancel" in status:
            sys.exit(f"Kaggle run failed ({status}). Check logs at: https://www.kaggle.com/code/{kernel_id}")
        if time.time() - start > MAX_HOURS * 3600:
            sys.exit(f"Timed out after {MAX_HOURS}h. Check: https://www.kaggle.com/code/{kernel_id}")
        time.sleep(POLL_SECONDS)


def main() -> None:
    user = get_username()
    kernel_id = f"{user}/{SLUG}"
    bundle_code = build_bundle()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        code_file = tmp_dir / "run_experiment.py"
        code_file.write_text(bundle_code, encoding="utf-8")
        meta = {
            "id": kernel_id,
            "title": SLUG,
            "code_file": code_file.name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (tmp_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Pushing to Kaggle GPU:", kernel_id)
        print(kaggle("kernels", "push", "-p", str(tmp_dir)).strip())

    time.sleep(10)
    wait_for_kernel(kernel_id)

    run_dir = REPO / "runs" / f"{datetime.now():%Y-%m-%d_%H-%M}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", kernel_id, "-p", str(run_dir)).strip())

    metrics_file = next(run_dir.rglob("metrics.json"), None)
    report_file = next(run_dir.rglob("report.html"), None)
    if metrics_file:
        print("\n===== METRICS SUMMARY =====")
        print(metrics_file.read_text(encoding="utf-8"))
    if report_file:
        print(f"\nReport ready: {report_file}")
        if sys.platform == "darwin":
            subprocess.run(["open", str(report_file)], check=False)


if __name__ == "__main__":
    main()
