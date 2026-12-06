"""Where testers' recordings wait while the laptop is off: a private Hugging Face dataset.

Layout of the dataset:
    scenarios.json                     the situations, pushed from the laptop
    testers/<token>.json               who recorded and what they agreed to
    recordings/<client_id>.json        one per recording: tester, situation, expected category
    recordings/<client_id>.<ext>       the audio

FolderRemote does the same with a plain folder, for tests and for trying the setup without an account.
"""

import os
import shutil
from fnmatch import fnmatch
from pathlib import Path


class FolderRemote:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.label = str(self.root)

    def pull(self, dest: Path, patterns: list[str]):
        for src in self.root.rglob("*"):
            rel = src.relative_to(self.root).as_posix()
            if src.is_file() and any(fnmatch(rel, p) for p in patterns):
                out = dest / rel
                if not out.exists() or out.stat().st_size != src.stat().st_size:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, out)

    def push(self, files: dict[str, Path], message: str = ""):
        for rel, src in files.items():
            out = self.root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)

    def delete(self, paths: list[str], message: str = ""):
        for rel in paths:
            (self.root / rel).unlink(missing_ok=True)


class HFRemote:
    def __init__(self, repo_id: str, token: str):
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.token = token
        self.api = HfApi(token=token)
        self.label = f"huggingface.co/datasets/{repo_id}"

    def pull(self, dest: Path, patterns: list[str]):
        from huggingface_hub import snapshot_download

        # Files already in dest with the same content are not downloaded again
        snapshot_download(self.repo_id, repo_type="dataset", local_dir=dest, allow_patterns=patterns, token=self.token)

    def push(self, files: dict[str, Path], message: str = "Add recordings"):
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(src)) for rel, src in files.items()]
        self.api.create_commit(self.repo_id, ops, commit_message=message, repo_type="dataset")

    def delete(self, paths: list[str], message: str = "Remove recordings"):
        from huggingface_hub import CommitOperationDelete

        have = set(self.api.list_repo_files(self.repo_id, repo_type="dataset"))
        ops = [CommitOperationDelete(path_in_repo=p) for p in paths if p in have]
        if ops:
            self.api.create_commit(self.repo_id, ops, commit_message=message, repo_type="dataset")


def remote_from_env():
    """ALHAY_DATASET plus HF_TOKEN for Hugging Face, or ALHAY_REMOTE_DIR for a plain folder. None when neither is set."""
    folder = os.getenv("ALHAY_REMOTE_DIR")
    if folder:
        return FolderRemote(Path(folder))
    repo, token = os.getenv("ALHAY_DATASET"), os.getenv("HF_TOKEN")
    if repo and token:
        return HFRemote(repo, token)
    return None
