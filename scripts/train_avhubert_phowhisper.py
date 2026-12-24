import argparse
import importlib
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import WhisperForConditionalGeneration, WhisperTokenizer
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset_vsr import FairseqMouthROIDataset, vsr_collate_fn

def add_avhubert_paths(avhubert_root: str = "/content/av_hubert") -> Path:
    root = Path(avhubert_root)
    paths = [
        root,                  # để import avhubert.*
        root / "fairseq",      # để import fairseq.* (vì fairseq nằm lồng trong av_hubert/fairseq)
    ]
    for p in reversed(paths):
        if p.is_dir():
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)
    return root


add_avhubert_paths("/content/av_hubert")

def _register_avhubert_modules(avhubert_root: str = "/content/av_hubert"):
    add_avhubert_paths(avhubert_root)
    for mod in ("avhubert", "avhubert.hubconf", "fairseq_cli.train"):
        try:
            importlib.import_module(mod)
        except Exception:
            pass


class AVHuBERTVisualEncoderWrapper(nn.Module):
    """Chuẩn hóa output của checkpoint AV-HuBERT/Fairseq về (B, T_vis, D_vis)."""

    def __init__(self, fairseq_model: nn.Module):
        super().__init__()
        self.model = fairseq_model

    def forward(self, vids: torch.Tensor) -> torch.Tensor:
        # Chuẩn hóa vids về (B, 1, T, H, W)
        if vids.ndim == 4:
            vids = vids.unsqueeze(1)
        elif vids.ndim == 5 and vids.shape[1] != 1 and vids.shape[2] == 1:
            vids = vids.permute(0, 2, 1, 3, 4)

        batch_size = vids.shape[0]
        net_input = {"source": {"video": vids, "audio": None}, "padding_mask": None}

        if hasattr(self.model, "extract_finetune"):
            out = self.model.extract_finetune(**net_input)
            feats = out["encoder_out"] if isinstance(out, dict) else out[0]
        elif hasattr(self.model, "w2v_encoder"):
            out = self.model.w2v_encoder(net_input)
            feats = out["encoder_out"] if isinstance(out, dict) else out[0]
        elif hasattr(self.model, "encoder"):
            out = self.model.encoder(vids)
            feats = out["encoder_out"] if isinstance(out, dict) else out[0]
        else:
            out = self.model(**net_input, features_only=True)
            feats = out["x"] if isinstance(out, dict) else out[0]

        if isinstance(feats, (list, tuple)):
            feats = feats[0]

        # Fairseq thường trả (T, B, D) -> đổi về (B, T, D)
        if feats.ndim == 3 and feats.shape[0] != batch_size and feats.shape[1] == batch_size:
            feats = feats.transpose(0, 1)

        return feats.contiguous()


def load_avhubert_encoder(ckpt_path: str, device: torch.device):
    """Tải checkpoint AV-HuBERT qua Fairseq và trả về (wrapper, d_vis)."""
    _register_avhubert_modules()
    from fairseq import checkpoint_utils

    models, cfg, _ = checkpoint_utils.load_model_ensemble_and_task([str(ckpt_path)])
    base_model = models[0].to(device).eval()
    wrapper = AVHuBERTVisualEncoderWrapper(base_model).to(device).eval()

    d_vis = None
    for attr_path in (
        ("model", "encoder_embed_dim"),
        ("model", "w2v_args", "model", "encoder_embed_dim"),
        ("encoder_embed_dim",),
    ):
        cur = cfg
        ok = True
        for name in attr_path:
            cur = getattr(cur, name, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, int):
            d_vis = cur
            break

    if d_vis is None:
        d_vis = 1024 if "large" in str(ckpt_path).lower() else 768

    return wrapper, int(d_vis)


class VisualToWhisperProjector(nn.Module):
    """Chiếu đặc trưng từ AV-HuBERT (25 fps, D_vis) sang không gian ẩn của Whisper Decoder (50 Hz, D_dec)."""

    def __init__(self, d_vis: int, d_dec: int):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(d_vis, d_dec, kernel_size=4, stride=2, padding=1)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_dec)
        self.proj = nn.Linear(d_dec, d_dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_vis, D_vis) -> (B, 2*T_vis, D_dec)
        h = self.upsample(x.transpose(1, 2)).transpose(1, 2)
        h = self.act(h)
        h = self.norm(h)
        h = self.proj(h)
        return h


class AVHuBERTPhoWhisper(nn.Module):
    def __init__(self, visual_encoder, d_vis: int, whisper_model_name: str, use_lora: bool = True):
        super().__init__()
        self.visual_encoder = visual_encoder
        for p in self.visual_encoder.parameters():
            p.requires_grad = False

        whisper = WhisperForConditionalGeneration.from_pretrained(whisper_model_name)
        self.decoder = whisper.model.decoder
        self.proj_out = whisper.proj_out
        d_dec = whisper.config.d_model

        for p in self.decoder.parameters():
            p.requires_grad = False
        for p in self.proj_out.parameters():
            p.requires_grad = False

        if use_lora:
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
                lora_dropout=0.05,
                bias="none",
            )
            self.decoder = get_peft_model(self.decoder, lora_cfg)

        self.projector = VisualToWhisperProjector(d_vis=d_vis, d_dec=d_dec)

    def forward(self, vids: torch.Tensor, decoder_input_ids: torch.Tensor):
        with torch.no_grad():
            self.visual_encoder.eval()
            vis_feats = self.visual_encoder(vids).float()

        enc_hidden = self.projector(vis_feats)
        dec_out = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=enc_hidden,
        )
        logits = self.proj_out(dec_out.last_hidden_state)
        return logits


def _make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_ctx(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--avhubert-ckpt", required=True, help="Đường dẫn checkpoint AV-HuBERT pretrained")
    parser.add_argument("--whisper-model", default="openai/whisper-small")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--use-clean", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project = Path(args.project)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = WhisperTokenizer.from_pretrained(args.whisper_model, language="vietnamese", task="transcribe")
    pad_id = tokenizer.pad_token_id
    bos_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    if bos_id is None or bos_id == tokenizer.unk_token_id:
        bos_id = tokenizer.bos_token_id or pad_id

    suffix = "_clean" if args.use_clean else ""
    train_ds = FairseqMouthROIDataset(
        project / f"fairseq_data/train{suffix}.tsv",
        project / f"labels/train{suffix}.wrd",
        project / "tokenizer/vlr_bpe.model",
        max_frames=args.max_frames,
        is_train=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=vsr_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    visual_encoder, d_vis = load_avhubert_encoder(args.avhubert_ckpt, device)
    model = AVHuBERTPhoWhisper(visual_encoder, d_vis, args.whisper_model, use_lora=True).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = _make_scaler(enabled=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    start_epoch = 1
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.projector.load_state_dict(ckpt["projector"])
        if ckpt.get("decoder_lora"):
            set_peft_model_state_dict(model.decoder, ckpt["decoder_lora"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    if start_epoch > args.epochs:
        print(f"Đã hoàn thành tới epoch {start_epoch - 1} >= --epochs {args.epochs}. Tăng --epochs để train tiếp.")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.projector.train()
        model.decoder.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, 1):
            vids = batch[0].to(device, non_blocking=True)
            texts = batch[4]

            enc = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
            labels = enc.input_ids.to(device, non_blocking=True)
            decoder_input_ids = torch.full(
                (labels.size(0), labels.size(1)), bos_id, dtype=torch.long, device=device
            )
            decoder_input_ids[:, 1:] = labels[:, :-1]

            with _autocast_ctx(enabled=(device.type == "cuda")):
                logits = model(vids, decoder_input_ids)
                loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1)) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / step:.3f}")

        scheduler.step()
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"[Epoch {epoch:02d}] {time.time() - t0:.1f}s | train_loss={avg_loss:.4f}")

        lora_state = get_peft_model_state_dict(model.decoder)
        torch.save(
            {
                "epoch": epoch,
                "whisper_model": args.whisper_model,
                "d_vis": d_vis,
                "projector": model.projector.state_dict(),
                "decoder_lora": lora_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            },
            out_dir / "checkpoint_last.pt",
        )


if __name__ == "__main__":
    main()
