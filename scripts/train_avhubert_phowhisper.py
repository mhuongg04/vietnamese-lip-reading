import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import WhisperForConditionalGeneration, WhisperTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset_vsr import FairseqMouthROIDataset, vsr_collate_fn


def load_avhubert_encoder(ckpt_path: str, device: torch.device):
    """
    Thay/điều chỉnh hàm này cho khớp với wrapper AV-HuBERT trong repo của bạn.
    Yêu cầu output của encoder(vids): tensor shape (B, T_vis, D_vis), ví dụ D_vis=768 (base) hoặc 1024 (large).
    """
    # TODO: Nếu bạn dùng fairseq checkpoint_utils.load_model_ensemble_and_task:
    # models, _, _ = checkpoint_utils.load_model_ensemble_and_task([ckpt_path])
    # encoder = models[0].encoder
    raise NotImplementedError(
        "Hãy kết nối hàm load_avhubert_encoder() với wrapper AV-HuBERT hiện có của bạn "
        "và trả về (encoder, d_vis)."
    )


class VisualToWhisperProjector(nn.Module):
    """
    Chiếu đặc trưng từ AV-HuBERT (25 fps, D_vis) sang không gian ẩn của PhoWhisper Decoder (50 Hz, D_dec).
    """
    def __init__(self, d_vis: int, d_dec: int):
        super().__init__()
        self.net = nn.Sequential(
            # Upsample 2x theo trục thời gian: 25 fps -> 50 Hz cho khớp nhịp Whisper
            nn.ConvTranspose1d(d_vis, d_dec, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.LayerNorm(d_dec),
            nn.Linear(d_dec, d_dec),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T_vis, D_vis)
        h = self.net[0](x.transpose(1, 2)).transpose(1, 2)  # (B, 2*T_vis, D_dec)
        h = self.net[1](h)
        h = self.net[2](h)
        h = self.net[3](h)
        return h


class AVHuBERTPhoWhisper(nn.Module):
    def __init__(self, visual_encoder, d_vis: int, whisper_model_name: str, use_lora: bool = True):
        super().__init__()
        self.visual_encoder = visual_encoder
        # Đóng băng visual encoder ở giai đoạn đầu để train nhanh & ổn định
        for p in self.visual_encoder.parameters():
            p.requires_grad = False

        whisper = WhisperForConditionalGeneration.from_pretrained(whisper_model_name)
        # Bỏ hẳn Audio Encoder vì ta chỉ có video không tiếng
        self.decoder = whisper.model.decoder
        self.proj_out = whisper.proj_out
        d_dec = whisper.config.d_model

        # Đóng băng decoder gốc & proj_out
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
            vis_feats = self.visual_encoder(vids)  # (B, T_vis, D_vis)
        enc_hidden = self.projector(vis_feats)     # (B, 2*T_vis, D_dec)

        dec_out = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=enc_hidden,
        )
        logits = self.proj_out(dec_out.last_hidden_state)  # (B, L, Vocab)
        return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--avhubert-ckpt", required=True, help="Đường dẫn checkpoint AV-HuBERT pretrained")
    parser.add_argument("--whisper-model", default="vinai/PhoWhisper-small")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--use-clean", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project = Path(args.project)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dùng tokenizer tiếng Việt của PhoWhisper (không dùng vlr_bpe.model của nhánh CTC)
    tokenizer = WhisperTokenizer.from_pretrained(args.whisper_model, language="vietnamese", task="transcribe")
    pad_id = tokenizer.pad_token_id
    bos_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

    suffix = "_clean" if args.use_clean else ""
    train_ds = FairseqMouthROIDataset(
        project / f"fairseq_data/train{suffix}.tsv",
        project / f"labels/train{suffix}.wrd",
        project / "tokenizer/vlr_bpe.model",  # Chỉ giữ để init dataset cũ; text thật sẽ tokenize bằng Whisper
        max_frames=args.max_frames,
        is_train=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=2, collate_fn=vsr_collate_fn, pin_memory=True,
    )

    visual_encoder, d_vis = load_avhubert_encoder(args.avhubert_ckpt, device)
    model = AVHuBERTPhoWhisper(visual_encoder, d_vis, args.whisper_model, use_lora=True).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    start_epoch = 1
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.projector.load_state_dict(ckpt["projector"])
        model.decoder.load_state_dict(ckpt["decoder_lora"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, (vids, _, _, _, texts) in enumerate(pbar, 1):
            vids = vids.to(device, non_blocking=True)

            # Tokenize text tiếng Việt bằng tokenizer của PhoWhisper
            enc = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
            labels = enc.input_ids.to(device, non_blocking=True)
            decoder_input_ids = torch.full(
                (labels.size(0), labels.size(1)), bos_id, dtype=torch.long, device=device
            )
            decoder_input_ids[:, 1:] = labels[:, :-1]

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(vids, decoder_input_ids)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1)) / args.grad_accum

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
        print(f"[Epoch {epoch:02d}] {time.time() - t0:.1f}s | train_loss={running_loss / len(train_loader):.4f}")

        # Chỉ lưu projector + LoRA + optimizer -> checkpoint rất nhẹ (vài chục MB)
        lora_state = {k: v for k, v in model.decoder.state_dict().items() if "lora_" in k}
        torch.save({
            "epoch": epoch,
            "projector": model.projector.state_dict(),
            "decoder_lora": lora_state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
        }, out_dir / "checkpoint_last.pt")


if __name__ == "__main__":
    main()
