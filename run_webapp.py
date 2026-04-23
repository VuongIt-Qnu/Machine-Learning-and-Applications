"""
run_webapp.py
-------------
Script tiện lợi: tự động train (nếu chưa có) rồi khởi động Flask server.

Cách dùng:
    python run_webapp.py              # train 4 ML cổ điển rồi chạy web
    python run_webapp.py --bert       # kèm PhoBERT
    python run_webapp.py --skip-train # bỏ qua train, chạy ngay app
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "webapp" / "models"


def models_exist() -> bool:
    return any(MODELS_DIR.glob("*.joblib"))


def train(bert: bool) -> int:
    cmd = [sys.executable, "-m", "webapp.train_and_save"]
    if bert:
        cmd.append("--bert")
    print(f"$ {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def run_app() -> int:
    cmd = [sys.executable, "-m", "webapp.app"]
    print(f"$ {' '.join(cmd)}")
    print("→ Mở http://127.0.0.1:5000/ trong trình duyệt.")
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", action="store_true", help="bật huấn luyện PhoBERT")
    ap.add_argument("--skip-train", action="store_true", help="không train, chạy ngay")
    args = ap.parse_args()

    if not args.skip_train and (not models_exist() or args.bert):
        rc = train(args.bert)
        if rc != 0:
            print(f"[!] Train thất bại (exit {rc}). Dừng.")
            return rc
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
