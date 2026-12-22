# Vietnamese Lip Reading (AV-HuBERT)

Repo này tách toàn bộ pipeline từ notebook `Vietnamese_Lip_Reading_Standalone_Training.ipynb` thành các module Python rõ ràng để dễ quản lý, tái lập thí nghiệm và push lên GitHub.

## Cấu trúc thư mục

```text
vietnamese_lip_reading/
├── configs/
│   └── vietnamese_vsr.yaml       # Cấu hình Hydra mẫu cho AV-HuBERT Seq2Seq
├── scripts/
│   ├── setup_env.py              # Tạo virtualenv Python 3.9, cài dependencies, clone av_hubert + fairseq
│   ├── preprocess.py             # Tạo manifest, detect landmarks, align mouth ROI (96x96, 25fps) & QC
│   ├── prepare_fairseq_data.py   # Chuẩn hóa transcript, tạo train/valid/test .tsv, .wrd & dict.wrd.txt
│   ├── train.py                  # Chạy Hydra fine-tuning (hỗ trợ clean run & gradual unfreezing/resume)
│   └── audit_and_repair.py       # Quét & sửa file mouth_roi lỗi moov atom bằng ffmpeg
├── src/
│   ├── __init__.py
│   ├── text_utils.py             # Chuẩn hóa tiếng Việt (NFC, bỏ dấu câu, tùy chọn bỏ thanh điệu)
│   └── metrics.py                # Tính CER / WER bằng khoảng cách Levenshtein
├── notebooks/
│   └── run_pipeline.ipynb        # Notebook gọn cho Google Colab: clone repo, mount Drive và chạy các script
├── .gitignore
├── requirements.txt
└── README.md
```

## Cách sử dụng trên Google Colab

1. Push thư mục này lên GitHub repo của bạn.
2. Mở file `notebooks/run_pipeline.ipynb` trên Colab.
3. Mount Google Drive, clone repo từ GitHub và chạy từng cell theo thứ tự:
   - `scripts/setup_env.py`
   - `scripts/audit_and_repair.py` (khuyến nghị chạy trước khi train lại)
   - `scripts/prepare_fairseq_data.py` (nếu cần tạo lại `.tsv`/`.wrd`/`dict.wrd.txt`)
   - `scripts/train.py` (chọn `--mode clean` hoặc `--mode resume`)
4. Dùng `src/metrics.py` để đánh giá `CER` / `WER` (có dấu & không dấu) trên tập `valid`/`test`.
