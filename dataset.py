"""
dataset.py
----------
Script tải bộ dữ liệu UIT-VSFC từ Hugging Face
    huggingface.co/datasets/uitnlp/vietnamese_students_feedback

Chạy trực tiếp:
    python dataset.py

Script sẽ:
 1. Tải ba split train / validation / test.
 2. Chuẩn hoá cột về `text`, `label` (0: negative, 1: neutral, 2: positive).
 3. Lưu ra uit_vsfc_train.csv / _dev.csv / _test.csv trong thư mục hiện tại.
 4. In tóm tắt phân phối nhãn.
"""

from __future__ import annotations
import sys
import pandas as pd

HF_ID = "uitnlp/vietnamese_students_feedback"
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi tên cột về chuẩn text / label."""
    cols = {c.lower(): c for c in df.columns}
    text_col = cols.get("sentence") or cols.get("text") or list(df.columns)[0]
    lbl_col = cols.get("sentiment") or cols.get("label") or list(df.columns)[1]
    out = pd.DataFrame(
        {
            "text": df[text_col].astype(str).tolist(),
            "label": df[lbl_col].astype(int).tolist(),
        }
    )
    return out.dropna().reset_index(drop=True)


def load_via_datasets() -> dict | None:
    """Cách 1: dùng thư viện Hugging Face `datasets`."""
    try:
        from datasets import load_dataset

        ds = load_dataset(HF_ID)
        return {
            "train": _standardize(ds["train"].to_pandas()),
            "dev": _standardize(ds["validation"].to_pandas()),
            "test": _standardize(ds["test"].to_pandas()),
        }
    except Exception as exc:
        print(f"[!] load_dataset thất bại: {exc}")
        return None


def load_via_parquet() -> dict | None:
    """Cách 2: tải trực tiếp file parquet public trên Hugging Face."""
    base = f"https://huggingface.co/datasets/{HF_ID}/resolve/main/data"
    urls = {
        "train": f"{base}/train-00000-of-00001.parquet",
        "dev": f"{base}/validation-00000-of-00001.parquet",
        "test": f"{base}/test-00000-of-00001.parquet",
    }
    try:
        return {k: _standardize(pd.read_parquet(v)) for k, v in urls.items()}
    except Exception as exc:
        print(f"[!] Đọc parquet thất bại: {exc}")
        return None


def main() -> int:
    data = load_via_datasets() or load_via_parquet()
    if data is None:
        print("Không tải được dataset. Vui lòng kiểm tra kết nối mạng "
              "hoặc cài đặt: pip install datasets pandas pyarrow")
        return 1

    for split, df in data.items():
        out = f"uit_vsfc_{split}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        dist = df["label"].value_counts().sort_index().to_dict()
        dist_str = ", ".join(f"{ID2LABEL[k]}={v}" for k, v in dist.items())
        print(f"[+] Saved {out:<22} | {len(df):>5} rows | {dist_str}")

    print("\nHoàn tất. Dùng `pandas.read_csv('uit_vsfc_train.csv')` để nạp lại.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
