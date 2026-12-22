import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import calc_cer_wer


def average_checkpoints(python_bin: str, repo: str, ckpt_paths, out_ckpt: Path):
    if len(ckpt_paths) == 1:
        return Path(ckpt_paths[0])
    avg_script = Path(repo) / "fairseq/scripts/average_checkpoints.py"
    if not avg_script.exists():
        raise FileNotFoundError(f"Không tìm thấy {avg_script}")
    cmd = [
        python_bin, str(avg_script),
        "--inputs", *[str(p) for p in ckpt_paths],
        "--output", str(out_ckpt),
    ]
    print(">>> Averaging:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_ckpt


def parse_hyp_ref_from_log(log_text: str):
    refs, hyps = [], []
    for line in log_text.splitlines():
        m_ref = re.match(r"^REF:(.*)$", line.strip())
        m_hyp = re.match(r"^HYP:(.*)$", line.strip())
        if m_ref:
            refs.append(m_ref.group(1).strip())
        elif m_hyp:
            hyps.append(m_hyp.group(1).strip())
    return refs, hyps


def run_decode_and_eval(
    python_bin: str,
    repo: str,
    ckpt_path: Path,
    data_dir: Path,
    label_dir: Path,
    tokenizer_model: Path,
    subset: str,
    beam: int,
    lenpen: float,
    no_repeat_ngram_size: int,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_script = Path(repo) / "avhubert/clustering/eval_s2s.py"
    if not infer_script.exists():
        # Fallback: dùng fairseq-generate nếu người dùng có cấu hình chuẩn
        infer_cmd = [
            python_bin, "-m", "fairseq_cli.generate",
            str(data_dir),
            "--user-dir", str(Path(repo) / "avhubert"),
            "--task", "av_hubert_pretraining",
            "--path", str(ckpt_path),
            "--gen-subset", subset,
            "--beam", str(beam),
            "--lenpen", str(lenpen),
            "--no-repeat-ngram-size", str(no_repeat_ngram_size),
            "--max-tokens", "1500",
        ]
    else:
        infer_cmd = [
            python_bin, str(infer_script),
            "--config-dir", str(Path(repo) / "avhubert/conf/s2s/decode"),
            "--config-name", "s2s_decode",
            f"common_eval.path={ckpt_path}",
            f"dataset.gen_subset={subset}",
            f"override.data={data_dir}",
            f"override.label_dir={label_dir}",
            f"override.tokenizer_bpe_model={tokenizer_model}",
            f"generation.beam={beam}",
            f"generation.lenpen={lenpen}",
            f"generation.no_repeat_ngram_size={no_repeat_ngram_size}",
        ]

    print(">>> Decoding:", " ".join(infer_cmd))
    res = subprocess.run(infer_cmd, capture_output=True, text=True)
    log_file = out_dir / f"decode_{subset}_b{beam}_lp{lenpen}_nr{no_repeat_ngram_size}.log"
    full_log = (res.stdout or "") + "\n" + (res.stderr or "")
    log_file.write_text(full_log, encoding="utf-8")

    refs, hyps = parse_hyp_ref_from_log(full_log)
    if refs and len(refs) == len(hyps):
        m_tone = calc_cer_wer(refs, hyps, keep_tones=True)
        m_notone = calc_cer_wer(refs, hyps, keep_tones=False)
        print(
            f"[beam={beam}, lenpen={lenpen}, no_repeat={no_repeat_ngram_size}] "
            f"CER={m_tone['CER']:.4f}, WER={m_tone['WER']:.4f} | "
            f"NoTone CER={m_notone['CER']:.4f}, WER={m_notone['WER']:.4f}"
        )
    else:
        print(f"[INFO] Không tách được cặp REF/HYP tự động từ log. Xem chi tiết tại: {log_file}")


def main():
    parser = argparse.ArgumentParser(description="Average checkpoints & sweep decode (beam/lenpen/no_repeat_ngram)")
    parser.add_argument("--python-bin", default="/content/envs/avhubert/bin/python")
    parser.add_argument("--repo", default="/content/av_hubert")
    parser.add_argument("--project", default="/content/drive/MyDrive/Vietnamese_Lip_Reading")
    parser.add_argument("--exp-dir", required=True, help="Thư mục chứa các file checkpoint*.pt")
    parser.add_argument("--checkpoints", nargs="+", default=None, help="Danh sách file checkpoint cụ thể")
    parser.add_argument("--subset", default="valid")
    parser.add_argument("--beams", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--lenpens", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    args = parser.parse_args()

    project = Path(args.project)
    exp_dir = Path(args.exp_dir)
    if args.checkpoints:
        ckpts = [Path(c) if Path(c).is_absolute() else exp_dir / c for c in args.checkpoints]
    else:
        ckpts = sorted(exp_dir.glob("checkpoint_best*.pt"))
        if not ckpts:
            ckpts = sorted(exp_dir.glob("checkpoint_*.pt"))[-3:]
    if not ckpts:
        raise FileNotFoundError(f"Không tìm thấy checkpoint nào trong {exp_dir}")

    print("Sử dụng checkpoints:", [c.name for c in ckpts])
    avg_ckpt = exp_dir / "checkpoint_avg.pt"
    target_ckpt = average_checkpoints(args.python_bin, args.repo, ckpts, avg_ckpt)

    eval_out = exp_dir / "eval_sweeps"
    for b in args.beams:
        for lp in args.lenpens:
            run_decode_and_eval(
                python_bin=args.python_bin,
                repo=args.repo,
                ckpt_path=target_ckpt,
                data_dir=project / "fairseq_data",
                label_dir=project / "labels",
                tokenizer_model=project / "tokenizer/vlr_bpe.model",
                subset=args.subset,
                beam=b,
                lenpen=lp,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                out_dir=eval_out,
            )


if __name__ == "__main__":
    main()