import argparse
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.conformer_ctc import ConformerCTCModel, ctc_greedy_decode
from src.dataset_vsr import FairseqMouthROIDataset, vsr_collate_fn
from src.metrics import calc_cer_wer


def evaluate(model, loader, criterion, sp, device):
    model.eval()
    total_loss, n_steps = 0.0, 0
    refs, hyps = [], []
    with torch.no_grad():
        for vids, vid_lens, flat_targets, tgt_lens, texts in tqdm(loader, desc="Validating", leave=False):
            vids = vids.to(device)
            vid_lens = vid_lens.to(device)
            flat_targets = flat_targets.to(device)
            tgt_lens = tgt_lens.to(device)

            log_probs = model(vids, vid_lens)  # (B, T, V+1)
            loss = criterion(log_probs.transpose(0, 1), flat_targets, vid_lens, tgt_lens)
            total_loss += float(loss.item())
            n_steps += 1

            hyps.extend(ctc_greedy_decode(log_probs, vid_lens, sp))
            refs.extend(texts)

    m_tone = calc_cer_wer(refs, hyps, keep_tones=True)
    m_notone = calc_cer_wer(refs, hyps, keep_tones=False)
    return total_loss / max(1, n_steps), m_tone, m_notone, refs[:3], hyps[:3]


def main():
    parser = argparse.ArgumentParser(description="Train Conformer-CTC trên dữ liệu mouth_roi đã xử lý")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/Vietnamese_Lip_Reading/experiments/conformer_ctc_v1")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint_last.pt để resume")
    parser.add_argument("--use-clean", action="store_true", help="Dùng train_clean.tsv / valid_clean.tsv nếu đã lọc QC")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    project = Path(args.project)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spm_path = project / "tokenizer/vlr_bpe.model"

    suffix = "_clean" if args.use_clean else ""
    train_ds = FairseqMouthROIDataset(
        project / f"fairseq_data/train{suffix}.tsv",
        project / f"labels/train{suffix}.wrd",
        spm_path,
        max_frames=args.max_frames,
        is_train=True,
    )
    valid_ds = FairseqMouthROIDataset(
        project / f"fairseq_data/valid{suffix}.tsv",
        project / f"labels/valid{suffix}.wrd",
        spm_path,
        max_frames=args.max_frames,
        is_train=False,
    )
    print(f"Loaded train={len(train_ds)} | valid={len(valid_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=vsr_collate_fn, pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=vsr_collate_fn, pin_memory=True,
    )

    sp = spm.SentencePieceProcessor()
    sp.load(str(spm_path))
    vocab_size = sp.get_piece_size()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConformerCTCModel(
        vocab_size=vocab_size, d_model=args.d_model, num_layers=args.num_layers,
    ).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_cer = float("inf")
    start_epoch = 1

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and device.type == "cuda":
            scaler.load_state_dict(ckpt["scaler"])
        best_cer = ckpt.get("best_cer", ckpt.get("val_cer", float("inf")))
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch} (best_cer={best_cer:.4f})")

    if start_epoch > args.epochs:
        print(f"start_epoch ({start_epoch}) > epochs ({args.epochs}), không còn epoch nào để chạy.")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, (vids, vid_lens, flat_targets, tgt_lens, _) in enumerate(pbar, 1):
            vids = vids.to(device, non_blocking=True)
            vid_lens = vid_lens.to(device, non_blocking=True)
            flat_targets = flat_targets.to(device, non_blocking=True)
            tgt_lens = tgt_lens.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                log_probs = model(vids, vid_lens)
                loss = criterion(log_probs.transpose(0, 1), flat_targets, vid_lens, tgt_lens) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / step:.3f}")

        scheduler.step()
        val_loss, m_tone, m_notone, sample_refs, sample_hyps = evaluate(model, valid_loader, criterion, sp, device)
        elapsed = time.time() - t0
        print(
            f"[Epoch {epoch:02d}] {elapsed:.1f}s | train_loss={running_loss/len(train_loader):.4f} | "
            f"val_loss={val_loss:.4f} | CER={m_tone['CER']:.4f} | WER={m_tone['WER']:.4f} | "
            f"NoTone CER={m_notone['CER']:.4f}"
        )
        for r, h in zip(sample_refs, sample_hyps):
            print(f"  REF: {r[:100]}")
            print(f"  HYP: {h[:100]}")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_cer": best_cer,
            "val_cer": m_tone["CER"],
            "val_wer": m_tone["WER"],
        }
        torch.save(ckpt, out_dir / "checkpoint_last.pt")
        if m_tone["CER"] < best_cer:
            best_cer = m_tone["CER"]
            ckpt["best_cer"] = best_cer
            torch.save(ckpt, out_dir / "checkpoint_best.pt")
            print(f"  --> Saved new best model (CER={best_cer:.4f})")


if __name__ == "__main__":
    main()
