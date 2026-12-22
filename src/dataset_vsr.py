from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset


def load_mouth_roi_frames(video_path: Path, crop_size: int = 88, is_train: bool = False) -> np.ndarray:
    """Đọc video mouth_roi (96x96, 25fps) thành tensor (T, 1, H, W) grayscale chuẩn hóa."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()

    if not frames:
        raise RuntimeError(f"Không đọc được frame nào từ {video_path}")

    vid = np.stack(frames, axis=0).astype(np.float32) / 255.0  # (T, H, W)
    _, h, w = vid.shape

    if is_train and h >= crop_size and w >= crop_size:
        top = np.random.randint(0, h - crop_size + 1)
        left = np.random.randint(0, w - crop_size + 1)
        vid = vid[:, top:top + crop_size, left:left + crop_size]
        if np.random.rand() < 0.5:
            vid = vid[:, :, ::-1].copy()
    else:
        top = max(0, (h - crop_size) // 2)
        left = max(0, (w - crop_size) // 2)
        vid = vid[:, top:top + crop_size, left:left + crop_size]

    # Chuẩn hóa theo mean/std giống AV-HuBERT
    vid = (vid - 0.421) / 0.165
    return vid[:, None, :, :]  # (T, 1, H, W)


def apply_time_mask(vid: torch.Tensor, max_mask_len: int = 12, num_masks: int = 2) -> torch.Tensor:
    """Time masking nhẹ để giảm overfitting & chống lặp."""
    t = vid.size(0)
    if t <= max_mask_len:
        return vid
    vid = vid.clone()
    for _ in range(num_masks):
        length = torch.randint(1, max_mask_len + 1, (1,)).item()
        start = torch.randint(0, max(1, t - length), (1,)).item()
        vid[start:start + length] = 0.0
    return vid


class FairseqMouthROIDataset(Dataset):
    """Đọc thẳng fairseq_data/{split}.tsv + labels/{split}.wrd + vlr_bpe.model."""

    def __init__(
        self,
        tsv_path: Path,
        wrd_path: Path,
        spm_model_path: Path,
        crop_size: int = 88,
        max_frames: int = 450,
        min_frames: int = 5,
        is_train: bool = False,
        time_mask: bool = True,
    ):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(spm_model_path))
        self.crop_size = crop_size
        self.is_train = is_train
        self.time_mask = time_mask

        tsv_lines = Path(tsv_path).read_text(encoding="utf-8").splitlines()[1:]
        wrd_lines = Path(wrd_path).read_text(encoding="utf-8").splitlines()
        assert len(tsv_lines) == len(wrd_lines), "Số dòng TSV và WRD không khớp!"

        self.samples: List[Tuple[Path, str, int]] = []
        for tline, wline in zip(tsv_lines, wrd_lines):
            parts = tline.split("\t")
            vpath = Path(parts[1])
            nframes = int(parts[3])
            text = wline.strip()
            if not text or not vpath.exists():
                continue
            if nframes < min_frames or (max_frames > 0 and nframes > max_frames):
                continue
            self.samples.append((vpath, text, nframes))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        vpath, text, _ = self.samples[idx]
        vid_np = load_mouth_roi_frames(vpath, crop_size=self.crop_size, is_train=self.is_train)
        vid = torch.from_numpy(vid_np)
        if self.is_train and self.time_mask:
            vid = apply_time_mask(vid)

        # CTC token IDs: shift +1 để dành index 0 cho <blank>
        token_ids = [tid + 1 for tid in self.sp.encode(text, out_type=int)]
        target = torch.tensor(token_ids, dtype=torch.long)
        return vid, target, text


def vsr_collate_fn(batch):
    """Pad batch video (B, T, 1, H, W) và nối target 1D cho nn.CTCLoss."""
    vids, targets, texts = zip(*batch)
    vid_lens = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    tgt_lens = torch.tensor([t.size(0) for t in targets], dtype=torch.long)

    max_t = int(vid_lens.max().item())
    _, c, h, w = vids[0].shape
    padded_vids = torch.zeros((len(vids), max_t, c, h, w), dtype=vids[0].dtype)
    for i, v in enumerate(vids):
        padded_vids[i, :v.size(0)] = v

    flat_targets = torch.cat(targets, dim=0)
    return padded_vids, vid_lens, flat_targets, tgt_lens, list(texts)