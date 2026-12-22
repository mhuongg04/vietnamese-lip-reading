import argparse
import subprocess
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm


def check_and_repair_split(tsv_path: Path, raw_root: Path, report_csv: Path, ffmpeg: str, repair: bool):
    rows = []
    lines = tsv_path.read_text(encoding="utf-8").splitlines()[1:]
    for line in tqdm(lines, desc=f"Auditing {tsv_path.name}"):
        parts = line.split("\t")
        fid, mouth_path = parts[0], Path(parts[1])
        ok, frames, fps = False, 0, 0.0

        if mouth_path.exists():
            cap = cv2.VideoCapture(str(mouth_path))
            if cap.isOpened():
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                ret, _ = cap.read()
                ok = bool(ret and frames > 0)
            cap.release()

        if not ok and repair:
            raw_mp4 = raw_root / f"{fid}.mp4"
            src = mouth_path if mouth_path.exists() else raw_mp4
            if src.exists():
                tmp_out = mouth_path.with_suffix(".fixed.mp4")
                cmd = [
                    ffmpeg, "-y", "-v", "error",
                    "-i", str(src),
                    "-movflags", "+faststart",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    str(tmp_out),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
                    tmp_out.replace(mouth_path)
                    ok = True

        rows.append({"fid": fid, "path": str(mouth_path), "ok": ok, "frames": frames, "fps": fps})

    df = pd.DataFrame(rows)
    df.to_csv(report_csv, index=False, encoding="utf-8-sig")
    print(f"{tsv_path.name}: total={len(df)} | bad={(~df['ok']).sum()} -> {report_csv}")


def main():
    parser = argparse.ArgumentParser(description="Quét và sửa video mouth_roi lỗi moov atom")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()

    project = Path(args.project)
    raw_root = project / "dataset/part1/part1"
    for split in ("train", "valid", "test"):
        check_and_repair_split(
            project / f"fairseq_data/{split}.tsv",
            raw_root,
            project / f"qc_{split}.csv",
            args.ffmpeg,
            args.repair,
        )


if __name__ == "__main__":
    main()
