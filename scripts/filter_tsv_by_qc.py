import argparse
from pathlib import Path
import pandas as pd


def filter_split(split: str, project: Path, min_frames: int = 1, max_frames: int = 500):
    qc_csv = project / f"qc_{split}.csv"
    tsv_path = project / f"fairseq_data/{split}.tsv"
    wrd_path = project / f"labels/{split}.wrd"

    if not qc_csv.exists():
        print(f"[SKIP] Không tìm thấy {qc_csv}. Hãy chạy audit_and_repair.py trước.")
        return
    if not tsv_path.exists() or not wrd_path.exists():
        print(f"[SKIP] Thiếu {tsv_path} hoặc {wrd_path}.")
        return

    qc = pd.read_csv(qc_csv)
    valid_fids = set(qc.loc[qc["ok"] == True, "fid"].astype(str))

    tsv_lines = tsv_path.read_text(encoding="utf-8").splitlines()
    wrd_lines = wrd_path.read_text(encoding="utf-8").splitlines()
    root_line = tsv_lines[0]
    data_lines = tsv_lines[1:]
    assert len(data_lines) == len(wrd_lines), f"{split}: số dòng TSV và WRD không khớp!"

    kept_tsv, kept_wrd = [], []
    dropped_qc, dropped_len = 0, 0

    for tline, wline in zip(data_lines, wrd_lines):
        parts = tline.split("\t")
        fid = parts[0]
        frames = int(parts[3])
        if fid not in valid_fids:
            dropped_qc += 1
            continue
        if frames < min_frames or (max_frames > 0 and frames > max_frames):
            dropped_len += 1
            continue
        kept_tsv.append(tline)
        kept_wrd.append(wline)

    out_tsv = project / f"fairseq_data/{split}_clean.tsv"
    out_wrd = project / f"labels/{split}_clean.wrd"
    out_tsv.write_text("\n".join([root_line] + kept_tsv) + "\n", encoding="utf-8")
    out_wrd.write_text("\n".join(kept_wrd) + "\n", encoding="utf-8")

    print(
        f"[{split.upper()}] giữ={len(kept_tsv)}/{len(data_lines)} | "
        f"loại_qc={dropped_qc} | loại_len={dropped_len} -> {out_tsv.name}, {out_wrd.name}"
    )


def main():
    parser = argparse.ArgumentParser(description="Lọc TSV/WRD theo báo cáo qc_*.csv và độ dài frame")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()

    project = Path(args.project)
    for split in ("train", "valid", "test"):
        filter_split(split, project, min_frames=args.min_frames, max_frames=args.max_frames)


if __name__ == "__main__":
    main()