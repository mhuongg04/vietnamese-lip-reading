import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None):
    print(">>>", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Cài đặt môi trường AV-HuBERT + Fairseq (Python 3.9)")
    parser.add_argument("--env-path", default="/content/envs/avhubert")
    parser.add_argument("--repo-path", default="/content/av_hubert")
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    env_path = Path(args.env_path)
    repo_path = Path(args.repo_path)
    python_bin = env_path / "bin/python"

    # 1. Cài uv & tạo virtualenv Python 3.9
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if args.recreate and env_path.exists():
        shutil.rmtree(env_path)
    if not python_bin.exists():
        run(["uv", "venv", env_path, "--python", "3.9"])

    # 2. Cài pip==24.0 và các thư viện nền tảng
    run(["uv", "pip", "install", "--python", python_bin, "pip==24.0"])
    run([
        python_bin, "-m", "pip", "install",
        "numpy==1.23.5",
        "python-speech-features==0.6",
        "sentencepiece==0.1.96",
        "editdistance==0.6.0",
        "omegaconf==2.0.6",
        "hydra-core==1.0.7",
        "opencv-python-headless==4.8.1.78",
        "scikit-image==0.21.0",
        "scikit-video==1.1.11",
        "tqdm",
        "pandas",
    ])
    run([python_bin, "-m", "pip", "install", "--only-binary=:all:", "dlib-bin==19.24.6"])

    # 3. Clone av_hubert & khởi tạo submodule fairseq
    if not (repo_path / "avhubert").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/av_hubert.git", repo_path])
    run(["git", "submodule", "update", "--init", "--recursive"], cwd=repo_path)

    # 4. Cài PyTorch cu121 & Fairseq editable
    run([
        python_bin, "-m", "pip", "install",
        "torch==2.1.2", "torchaudio==2.1.2", "torchvision==0.16.2",
        "--index-url", "https://download.pytorch.org/whl/cu121",
    ])
    run([python_bin, "-m", "pip", "install", "setuptools==68.2.2", "wheel", "packaging", "Cython"])
    run([
        python_bin, "-m", "pip", "install",
        "--editable", repo_path / "fairseq",
        "--no-build-isolation",
    ])

    # 5. Kiểm tra ffmpeg
    if shutil.which("ffmpeg") is None:
        run(["apt-get", "install", "-y", "-qq", "ffmpeg"])

    print("\nCài đặt hoàn tất:", python_bin)


if __name__ == "__main__":
    main()
