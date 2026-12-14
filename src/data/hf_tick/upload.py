"""Upload the staging tree built by build_staging.py to the HF dataset siesta-lab/cn-futures-tick.

    # quick check: README + meta + one monthly zip
    python upload.py --staging ~/hf_staging/cn-futures-tick --token-file token.json --pilot
    # everything (resumable; re-run after any interruption)
    python upload.py --staging ~/hf_staging/cn-futures-tick --token-file token.json --all

Network from the Mac goes through the HK SOCKS tunnel (link/hk_proxy.sh) + local pproxy
http://127.0.0.1:8899 -> set HTTPS_PROXY/HTTP_PROXY before running.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

REPO = "siesta-lab/cn-futures-tick"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--private", action="store_true")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--xet-batch", type=int, default=8,
                   help="files per xet pre-upload batch (hub default 256 = no progress/commit for hours)")
    a = p.parse_args()

    api = HfApi(token=json.loads(a.token_file.read_text())["hf_org_token"])
    url = api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    print("repo:", url)
    staging = a.staging.expanduser()

    if a.pilot:
        api.upload_folder(
            repo_id=a.repo, repo_type="dataset", folder_path=staging,
            allow_patterns=["README.md", "meta/*", "raw/monthly/2011/201101.zip"],
            commit_message="Add dataset card, meta and pilot pack 201101",
        )
        files = api.list_repo_files(a.repo, repo_type="dataset")
        print(f"{len(files)} files in repo:", files)
    else:
        import huggingface_hub._upload_large_folder as ulf
        ulf.UPLOAD_BATCH_SIZE_XET = a.xet_batch
        api.upload_large_folder(
            repo_id=a.repo, repo_type="dataset", folder_path=staging,
            allow_patterns=["README.md", "meta/*", "raw/**/*.zip"],
            num_workers=a.workers,
        )
        print("upload_large_folder finished")


if __name__ == "__main__":
    main()
