"""Put the full app (citizen app and staff screen) on a Hugging Face Space.

    $env:HF_TOKEN = "hf_..."
    python deploy_app.py

The Anthropic key is read from ANTHROPIC_API_KEY on this machine and stored as a Space secret.
Run it again after changing the app to update the Space.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SPACE = "alhay-app"
ROOT = Path(__file__).resolve().parent
FOLDERS = ["app", "static", "data"]


def main():
    token, key = os.getenv("HF_TOKEN"), os.getenv("ANTHROPIC_API_KEY")
    if not token:
        sys.exit('Set your token first:  $env:HF_TOKEN = "hf_..."')
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set in this window.")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_id = f"{user}/{SPACE}"

    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(space_id, "ANTHROPIC_API_KEY", key)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in FOLDERS:
            shutil.copytree(ROOT / name, stage / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for f in (ROOT / "space_app").iterdir():
            shutil.copyfile(f, stage / f.name)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=stage, commit_message="Update app")

    host = f"{user}-{SPACE}".lower().replace("_", "-").replace(".", "-")
    print(f"Space: https://huggingface.co/spaces/{space_id}")
    print(f"App (ready in about 10 minutes): https://{host}.hf.space/")
    print(f"Staff screen: https://{host}.hf.space/staff.html")


if __name__ == "__main__":
    main()
