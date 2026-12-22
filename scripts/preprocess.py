import argparse
import bz2
import os
import pickle
import shutil
import subprocess
import urllib.request
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm


def download_file(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return
    print("Đang tải:", dest.name)
    urllib.request.urlretrieve(url, dest)


def ensure_assets(asset_dir: Path):
    asset_dir.mkdir(parents=True, exist_ok=True)
    cnn_bz2 = asset_dir / "mmod_human_face_detector.dat.bz2"
    cnn_dat = asset_dir / "mmod_human_face_detector.dat"
    pred_bz2 = asset_dir / "shape_predictor_68_face_landmarks.dat.bz2"
    pred_dat = asset_dir / "shape_predictor_68_face_landmarks.dat"
    mean_face = asset_dir / "20words_mean_face.npy"

    download_file("http://dlib.net/files/mmod_human_face_detector.dat.bz2", cnn_bz2)
    if not cnn_dat.exists():
        with bz2.open(cnn_bz2, "rb") as src, open(cnn_dat, "wb") as dst:
            shutil.copyfileobj(src, dst)

    download_file("http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2", pred_bz2)
    if not pred_dat.exists():
        with bz2.open(pred_bz2, "rb") as src, open(pred_dat, "wb") as dst:
            shutil.copyfileobj(src, dst)

    download_file(
        "https://raw.githubusercontent.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks/master/preprocessing/20words_mean_face.npy",
        mean_face,
    )
    return cnn_dat, pred_dat, mean_face


def is_valid_landmark(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return pickle.load(f) is not None
    except Exception:
        return False


def is_valid_mouth_video(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ret, frame = cap.read()
    cap.release()
    return bool(ret and frame is not None and w == 96 and h == 96 and frames > 0 and abs(fps - 25.0) < 0.1)


def create_pending_manifest(all_manifest: Path, output_dir: Path, ext: str, pending_manifest: Path, validator):
    all_fids = all_manifest.read_text(encoding="utf-8").splitlines()
    pending = []
    for fid in all_fids:
        out_file = output_dir / f"{fid}.{ext}"
        if out_file.is_file() and validator(out_file):
            continue
        if out_file.exists():
            out_file.unlink()
        pending.append(fid)
    pending_manifest.write_text("\n".join(pending) + ("\n" if pending else ""), encoding="utf-8")
    print(f"[{ext}] Tổng: {len(all_fids)} | Còn cần xử lý: {len(pending)}")
    return pending


def main():
    parser = argparse.ArgumentParser(description="Chạy landmark detection, align mouth ROI và QC")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--repo", default="/content/av_hubert")
    parser.add_argument("--python-bin", default="/content/envs/avhubert/bin/python")
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    parser.add_argument("--step", choices=["all", "manifest", "landmark", "mouth", "qc"], default="all")
    args = parser.parse_args()

    project = Path(args.project)
    repo = Path(args.repo)
    raw_root = project / "dataset/part1/part1"
    asset_dir = project / "preprocessing_assets"
    landmark_dir = project / "landmarks"
    mouth_dir = project / "mouth_roi"
    all_manifest = project / "all_fids.txt"
    landmark_dir.mkdir(parents=True, exist_ok=True)
    mouth_dir.mkdir(parents=True, exist_ok=True)

    if args.step in ("all", "manifest"):
        dfs = [pd.read_csv(project / f"splits/{s}.csv") for s in ("train", "valid", "test")]
        all_df = pd.concat(dfs, ignore_index=True)
        all_df["fid"] = all_df["video"].apply(lambda x: Path(x).relative_to(raw_root).with_suffix("").as_posix())
        assert all_df["fid"].is_unique, "Có fid trùng lặp!"
        all_manifest.write_text("\n".join(all_df["fid"]) + "\n", encoding="utf-8")
        print(f"Đã tạo {all_manifest} ({len(all_df)} videos)")

    cnn_dat, pred_dat, mean_face = ensure_assets(asset_dir)

    if args.step in ("all", "landmark"):
        pending_lm = project / "pending_landmarks.txt"
        todo = create_pending_manifest(all_manifest, landmark_dir, "pkl", pending_lm, is_valid_landmark)
        if todo:
            cmd = [
                args.python_bin, "-u", str(repo / "avhubert/preparation/detect_landmark.py"),
                "--root", str(raw_root),
                "--landmark", str(landmark_dir),
                "--manifest", str(pending_lm),
                "--cnn_detector", str(cnn_dat),
                "--face_predictor", str(pred_dat),
                "--rank", "0", "--nshard", "1",
                "--ffmpeg", args.ffmpeg,
            ]
            subprocess.run(cmd, cwd=str(repo / "avhubert/preparation"), check=True)

    if args.step in ("all", "mouth"):
        pending_mouth = project / "pending_mouth.txt"
        todo = create_pending_manifest(all_manifest, mouth_dir, "mp4", pending_mouth, is_valid_mouth_video)
        if todo:
            cmd = [
                args.python_bin, str(repo / "avhubert/preparation/align_mouth.py"),
                "--video-direc", str(raw_root),
                "--landmark-direc", str(landmark_dir),
                "--filename-path", str(pending_mouth),
                "--save-direc", str(mouth_dir),
                "--mean-face", str(mean_face),
                "--crop-width", "96", "--crop-height", "96",
                "--rank", "0", "--nshard", "1",
                "--ffmpeg", args.ffmpeg,
            ]
            subprocess.run(cmd, check=True)

    if args.step in ("all", "qc"):
        fids = all_manifest.read_text(encoding="utf-8").splitlines()
        rows = []
        for fid in tqdm(fids, desc="QC mouth_roi"):
            p = mouth_dir / f"{fid}.mp4"
            ok = p.exists() and is_valid_mouth_video(p)
            rows.append({"fid": fid, "path": str(p), "valid": ok})
        qc = pd.DataFrame(rows)
        qc_path = project / "preprocessing_qc.csv"
        qc.to_csv(qc_path, index=False, encoding="utf-8-sig")
        print(f"QC xong: hợp lệ={int(qc['valid'].sum())} / {len(qc)} -> {qc_path}")


if __name__ == "__main__":
    main()
