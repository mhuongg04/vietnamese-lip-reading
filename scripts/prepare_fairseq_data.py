import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.text_utils import normalize_transcript


def prepare_split(split_name: str, csv_path: Path, raw_root: Path, mouth_dir: Path, fairseq_dir: Path, label_dir: Path):
    df = pd.read_csv(csv_path)
    tsv_path = fairseq_dir / f"{split_name}.tsv"
    wrd_path = label_dir / f"{split_name}.wrd"
    records, errors = [], []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Preparing {split_name}"):
        raw_path = Path(str(row["video"]))
        try:
            rel = raw_path.relative_to(raw_root)
        except ValueError:
            errors.append((idx, str(raw_path), "outside_raw_root"))
            continue

        mouth_path = mouth_dir / rel
        if not mouth_path.exists():
            errors.append((idx, str(mouth_path), "missing_mouth_roi"))
            continue

        cap = cv2.VideoCapture(str(mouth_path))
        if not cap.isOpened():
            cap.release()
            errors.append((idx, str(mouth_path), "unreadable"))
            continue
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if frames <= 0 or w != 96 or h != 96 or abs(fps - 25.0) >= 0.1:
            errors.append((idx, str(mouth_path), "qc_failed"))
            continue

        transcript = normalize_transcript(row["transcript"])
        if not transcript:
            errors.append((idx, str(mouth_path), "empty_transcript"))
            continue

        records.append({
            "fid": rel.with_suffix("").as_posix(),
            "video": str(mouth_path.resolve()),
            "frames": frames,
            "transcript": transcript,
        })

    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("/\n")
        for r in records:
            f.write("\t".join([r["fid"], r["video"], "-", str(r["frames"]), "0"]) + "\n")

    with open(wrd_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r["transcript"] + "\n")

    print(f"[{split_name.upper()}] hợp lệ={len(records)} | loại={len(errors)}")


def build_dict(spm_vocab: Path, dict_path: Path):
    special_tokens = {"<s>", "</s>", "<unk>", "<pad>"}
    pieces = []
    with open(spm_vocab, "r", encoding="utf-8") as f:
        for line in f:
            piece = line.rstrip("\n").split("\t")[0]
            if piece and piece not in special_tokens and piece not in pieces:
                pieces.append(piece)
    with open(dict_path, "w", encoding="utf-8") as f:
        for p in pieces:
            f.write(f"{p} 1\n")
    print(f"Đã tạo dictionary: {dict_path} ({len(pieces)} tokens)")


def main():
    parser = argparse.ArgumentParser(description="Tạo fairseq .tsv, .wrd và dict.wrd.txt")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    args = parser.parse_args()

    project = Path(args.project)
    raw_root = project / "dataset/part1/part1"
    mouth_dir = project / "mouth_roi"
    fairseq_dir = project / "fairseq_data"
    label_dir = project / "labels"
    fairseq_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        prepare_split(split, project / f"splits/{split}.csv", raw_root, mouth_dir, fairseq_dir, label_dir)

    build_dict(project / "tokenizer/vlr_bpe.vocab", label_dir / "dict.wrd.txt")


if __name__ == "__main__":
    main()
