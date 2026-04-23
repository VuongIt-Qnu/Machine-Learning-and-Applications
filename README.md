# Hệ thống Phân tích Cảm xúc Bình luận Video

Đồ án cuối kỳ môn **Machine Learning and Applications**.
Bộ dữ liệu: [`uitnlp/vietnamese_students_feedback`](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) (UIT-VSFC) — 3 lớp: Negative / Neutral / Positive.

Dự án gồm **2 phần lớn**:

1. **Phần thực nghiệm & báo cáo** — notebook + .docx + slides.
2. **Ứng dụng web demo** (`webapp/`) — giao diện *Comment Evaluation* cho phép chọn 1 trong 5 mô hình và đánh giá bình luận trực tiếp:
   - Logistic Regression (TF-IDF)
   - Naive Bayes (TF-IDF)
   - SVM — LinearSVC (TF-IDF)
   - Random Forest (TF-IDF)
   - BERT (PhoBERT — CLS embedding + Logistic head)

## Cấu trúc thư mục

```
Machine Learning and Applications/
├── BaoCaoCuoiKy.md / .docx          # Báo cáo tiểu luận
├── Slides_ThuyetTrinh.html          # Slides Reveal.js
├── ThucNghiem_ModelComparison.ipynb # Notebook thực nghiệm
├── dataset.py                       # Tải UIT-VSFC → CSV
├── uit_vsfc_{train,dev,test}.csv    # Dữ liệu đã tải
├── tao_bao_cao_docx.py              # Sinh .docx từ .md
├── requirements.txt
├── README.md
├── run_webapp.py                    # Chạy 1-click (train + Flask)
└── webapp/
    ├── __init__.py
    ├── preprocess.py                # Làm sạch văn bản tiếng Việt
    ├── train_and_save.py            # Huấn luyện 5 mô hình + lưu
    ├── app.py                       # Flask server
    ├── models/                      # *.joblib + metrics.json
    ├── templates/index.html
    └── static/style.css + app.js
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy nhanh (1 lệnh)

```bash
# train 4 mô hình cổ điển + mở web app
python run_webapp.py

# nếu muốn kèm BERT (cần thêm ~500 MB tải PhoBERT):
python run_webapp.py --bert
```

Sau khi server khởi động, truy cập **http://127.0.0.1:5000/**.

## Chạy thủ công (2 bước)

### 1. Huấn luyện mô hình

```bash
# 4 mô hình TF-IDF
python -m webapp.train_and_save

# thêm BERT (PhoBERT)
python -m webapp.train_and_save --bert
```

Script sẽ đọc `uit_vsfc_train.csv`, `uit_vsfc_dev.csv`, `uit_vsfc_test.csv`,
huấn luyện, lưu `webapp/models/*.joblib` và bảng chỉ số `webapp/models/metrics.json`.

> Nếu chưa có CSV, chạy `python dataset.py` trước.

### 2. Khởi động web app

```bash
python -m webapp.app
```

Mở http://127.0.0.1:5000/ rồi chọn mô hình, nhập bình luận, nhấn **Evaluate**.

## Giao diện

Màn hình chính gồm hai khối:

- **Comment Evaluation** — chọn mô hình, nhập bình luận, xem kết quả (nhãn, độ tin cậy, accuracy trên test).
- **Bảng so sánh các mô hình** — hiển thị accuracy và F1-macro của từng mô hình đã huấn luyện.

Giao diện dùng tông nâu-beige ấm, chữ to, responsive trên mobile, hỗ trợ **Ctrl+Enter** để gửi nhanh.

## API (nếu muốn tích hợp)

- `GET  /api/health` — danh sách mô hình đã nạp.
- `GET  /api/models` — metadata và accuracy từng mô hình.
- `POST /api/predict`
  - Body JSON: `{"model": "logistic_regression", "text": "..." }`
  - Trả về: `{label, confidence, probabilities, accuracy, ...}`

## Xuất báo cáo DOCX / PDF

Nếu có Pandoc:

```bash
pandoc BaoCaoCuoiKy.md -o BaoCaoCuoiKy.docx --toc --number-sections
pandoc BaoCaoCuoiKy.md -o BaoCaoCuoiKy.pdf --toc --pdf-engine=xelatex
```

Hoặc chạy `python tao_bao_cao_docx.py` để sinh file `.docx` chuyên nghiệp.

## Lưu ý

- BERT không bắt buộc. Web app vẫn hoạt động với 4 mô hình TF-IDF nếu không train BERT.
- Lần đầu chạy BERT, HuggingFace sẽ tải mô hình nền `vinai/phobert-base` (~500 MB) vào cache.
- Pipeline đã thêm `class_weight="balanced"` cho các mô hình cổ điển để giảm thiên lệch giữa 3 lớp.
