"""
install_bert.py
---------------
Cài tự động các thư viện cần cho BERT (PhoBERT):
    - torch (CPU wheel — nhẹ hơn)
    - transformers
    - sentencepiece (tokenizer phụ trợ một số mô hình tiếng Việt)

Dùng:
    python install_bert.py
"""
from __future__ import annotations

import platform
import subprocess
import sys


def run(cmd: list[str]) -> int:
    print("\n$ " + " ".join(cmd))
    return subprocess.call(cmd)


def already_installed() -> bool:
    try:
        import torch  # noqa
        import transformers  # noqa
        return True
    except Exception:
        return False


def main() -> int:
    if already_installed():
        print("[✓] Đã cài torch + transformers. Không cần làm gì thêm.")
        return 0

    py = sys.executable
    print(f"Python: {py}")
    print(f"OS    : {platform.system()} {platform.release()}")

    # Nâng cấp pip trước (tránh lỗi wheel cũ)
    run([py, "-m", "pip", "install", "--upgrade", "pip"])

    # Torch CPU wheel nhẹ hơn bản GPU rất nhiều (~200MB thay vì 2GB)
    rc = run([
        py, "-m", "pip", "install",
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch",
    ])
    if rc != 0:
        print("[!] Cài torch từ index CPU thất bại — thử lại bằng PyPI chuẩn.")
        rc = run([py, "-m", "pip", "install", "torch"])
        if rc != 0:
            print("[x] Không cài được torch. Kiểm tra mạng hoặc phiên bản Python.")
            return rc

    # Các gói còn lại
    rc = run([py, "-m", "pip", "install", "transformers", "sentencepiece", "protobuf"])
    if rc != 0:
        return rc

    # Kiểm tra lại
    if already_installed():
        print("\n[✓] Đã cài xong torch + transformers. Giờ chạy:")
        print("    python run_webapp.py")
        return 0

    print("[!] Cài xong nhưng không import được. Thử `python -c 'import torch, transformers'`.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
