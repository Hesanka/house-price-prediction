"""Publish the prepared dataset + data card to Hugging Face Datasets (public).

uv run python scripts/publish_dataset.py --repo YOUR_HF_USER/western-province-house-prices
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True, private=False)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copy("data/DATA_CARD.md", t / "README.md")
        (t / "data").mkdir()
        for name in ("train", "eval", "future", "recent"):
            shutil.copy(f"data/prepared/{name}.csv", t / "data" / f"{name}.csv")
        shutil.copy("data/land/land_valuation_indicator_values.csv", t / "data" / "cbsl_lvi.csv")
        api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=tmp,
            commit_message="Publish prepared dataset",
        )
    print(f"https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
