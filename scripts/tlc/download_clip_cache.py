"""
Download openai/clip-vit-large-patch14-336 into the Hugging Face hub cache.
Run in conda env TLC (or any env with huggingface_hub installed):

  conda activate TLC
  cd repo_root
  python scripts/tlc/download_clip_cache.py

Uses default cache: Windows ~ %USERPROFILE%\\.cache\\huggingface\\hub
Override with env HF_HOME or HUGGINGFACE_HUB_CACHE if needed.
"""
from huggingface_hub import snapshot_download

REPO_ID = "openai/clip-vit-large-patch14-336"


def main():
    path = snapshot_download(repo_id=REPO_ID)
    print("Download OK:", path)


if __name__ == "__main__":
    main()
