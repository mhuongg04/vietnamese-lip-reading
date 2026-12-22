import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class VisualFrontend(nn.Module):
    """3D Conv frontend + ResNet18 2D trích đặc trưng khẩu hình theo từng frame."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.frontend3d = nn.Sequential(
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        resnet = tvm.resnet18(weights=None)
        self.backbone = nn.Sequential(
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 1, H, W) -> (B, 1, T, H, W)
        x = x.transpose(1, 2)
        x = self.frontend3d(x)  # (B, 64, T, H', W')
        b, c, t, h, w = x.shape
        x = x.transpose(1, 2).contiguous().view(b * t, c, h, w)
        x = self.backbone(x).view(b, t, 512)
        return self.proj(x)  # (B, T, out_dim)


class SwishConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = self.norm(x)
        h = F.glu(self.pw1(h), dim=-1)  # (B, T, D)
        h = h.transpose(1, 2)
        h = self.bn(self.dw(h))
        h = F.silu(h).transpose(1, 2)
        return x + self.drop(self.pw2(h))


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, ff_mult: int = 4, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)
        self.conv = SwishConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        h = self.norm_attn(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop_attn(attn_out)
        x = self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


class ConformerCTCModel(nn.Module):
    """Mô hình thay thế nhẹ cho T4: 3D-CNN + ResNet18 + Conformer + CTC Head."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 6,
        kernel_size: int = 15,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.frontend = VisualFrontend(out_dim=d_model)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model=d_model, nhead=nhead, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_layers)
        ])
        # vocab_size + 1 vì index 0 là <blank> của CTC
        self.ctc_head = nn.Linear(d_model, vocab_size + 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.in_drop(self.frontend(x))  # (B, T, D)
        max_t = h.size(1)
        device = h.device
        pad_mask = torch.arange(max_t, device=device).unsqueeze(0) >= lengths.unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        logits = self.ctc_head(h)  # (B, T, V+1)
        return F.log_softmax(logits, dim=-1)


def ctc_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, sp) -> list:
    """Giải mã tham lam CTC, bỏ blank (0) và gộp token lặp liên tiếp."""
    preds = log_probs.argmax(dim=-1).cpu().tolist()
    texts = []
    for seq, length in zip(preds, lengths.cpu().tolist()):
        out_ids = []
        prev = None
        for tid in seq[:length]:
            if tid != 0 and tid != prev:
                out_ids.append(tid - 1)  # shift lại về SentencePiece ID gốc
            prev = tid
        texts.append(sp.decode(out_ids).strip())
    return texts