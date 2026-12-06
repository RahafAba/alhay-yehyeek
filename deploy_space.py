"""Put the recording page on a Hugging Face Space, with a private dataset to keep the recordings.

    $env:HF_TOKEN = "hf_..."      (a token with write access, from huggingface.co/settings/tokens)
    python deploy_space.py

Run it again after changing test.html or the collector to update the Space.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SPACE = "alhay-yehyeek"
DATASET = "alhay-recordings"
ROOT = Path(__file__).resolve().parent
FILES = [
    "app/__init__.py", "app/cloud.py", "app/collect.py", "app/db.py", "app/sync.py", "app/taxonomy.py", "app/testing.py",
    "static/test.html", "static/base.css",
    "data/categories.json", "data/municipalities.json", "data/scenarios.json",
]


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit('Set your token first:  $env:HF_TOKEN = "hf_..."')
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_id, dataset_id = f"{user}/{SPACE}", f"{user}/{DATASET}"

    api.create_repo(dataset_id, repo_type="dataset", private=True, exist_ok=True)
    print(f"Private dataset: https://huggingface.co/datasets/{dataset_id}")

    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(space_id, "HF_TOKEN", token)
    api.add_space_secret(space_id, "ALHAY_DATASET", dataset_id)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rel in FILES:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, stage / rel)
        for f in (ROOT / "space").iterdir():
            shutil.copyfile(f, stage / f.name)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=stage, commit_message="Update recording page")

    host = f"{user}-{SPACE}".lower().replace("_", "-").replace(".", "-")
    print(f"Space: https://huggingface.co/spaces/{space_id}")
    print(f"Link to send people (ready in a few minutes): https://{host}.hf.space/test.html")
    print()
    print("On the laptop, so the server pulls these recordings:")
    print(f'  setx ALHAY_DATASET "{dataset_id}"')
    print('  setx HF_TOKEN "<the same token>"')
    print("then open a new PowerShell window.")


if __name__ == "__main__":
    main()
