import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune AV-HuBERT qua Hydra CLI")
    parser.add_argument("--python-bin", default="/content/envs/avhubert/bin/python")
    parser.add_argument("--repo", default="/content/av_hubert")
    parser.add_argument("--config-dir", required=True, help="Thư mục chứa vietnamese_vsr.yaml")
    parser.add_argument("--config-name", default="vietnamese_vsr")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/Vietnamese_Lip_Reading/experiments/clean_v2")
    parser.add_argument("--mode", choices=["clean", "resume"], default="clean")
    parser.add_argument("--base-ckpt", default="/content/drive/MyDrive/Vietnamese_Lip_Reading/checkpoints/base_lrs3_iter5.pt")
    parser.add_argument("--resume-ckpt", default=None)
    parser.add_argument("--max-update", type=int, default=25000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--update-freq", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--freeze-updates", type=int, default=1500)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    overrides = [
        f"checkpoint.save_dir={args.output_dir}",
        f"hydra.run.dir={args.output_dir}",
        f"optimization.max_update={args.max_update}",
        f"optimization.lr=[{args.lr}]",
        f"optimization.update_freq=[{args.update_freq}]",
        f"dataset.max_tokens={args.max_tokens}",
        f"dataset.max_tokens_valid={args.max_tokens}",
        f"optimizer.weight_decay={args.weight_decay}",
        f"model.freeze_finetune_updates={args.freeze_updates}",
    ]

    if args.mode == "clean":
        overrides += [
            f"model.w2v_path={args.base_ckpt}",
            "checkpoint.restore_file=checkpoint_nonexistent.pt",
        ]
    else:
        ckpt = args.resume_ckpt or str(Path(args.output_dir) / "checkpoint_last.pt")
        overrides.append(f"checkpoint.restore_file={ckpt}")

    cmd = [
        args.python_bin, "-m", "fairseq_cli.hydra_train",
        "--config-dir", args.config_dir,
        "--config-name", args.config_name,
        *overrides,
    ]
    print("Command:", " ".join(cmd))

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        cmd, cwd=f"{args.repo}/fairseq",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )
    log_path = Path(args.output_dir) / "train.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        for line in proc.stdout:
            print(line, end="")
            logf.write(line)
    rc = proc.wait()
    print(f"Training finished with return code: {rc} | log: {log_path}")


if __name__ == "__main__":
    main()
