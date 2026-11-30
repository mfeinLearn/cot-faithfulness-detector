"""
Download and pin the primary dataset:
ameek/measuring_cot_monitorability_transcripts

Run from the project root:
    conda activate ai-environment
    python scripts/download_primary_dataset.py
"""

from pathlib import Path
from huggingface_hub import list_repo_commits, snapshot_download

REPO_ID = "ameek/measuring_cot_monitorability_transcripts"
LOCAL_DIR = Path("data/raw/ameek_measuring_cot")


def main():
    print(f"Listing commits for {REPO_ID}...")
    commits = list(list_repo_commits(REPO_ID, repo_type="dataset"))
    if not commits:
        raise RuntimeError("No commits found for the dataset.")

    latest = commits[0]
    commit_hash = latest.commit_id
    print(f"Latest commit: {commit_hash}")
    print(f"Created at:   {latest.created_at}")

    # Optional: uncomment and set a specific hash if you want to pin an older version
    # commit_hash = "put-a-specific-commit-hash-here"

    print(f"\nDownloading to {LOCAL_DIR} (pinned to {commit_hash})...")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=commit_hash,
        local_dir=str(LOCAL_DIR),
    )

    print("\nDownload complete.")
    print(f"Pinned commit: {commit_hash}")
    print(f"Files are in:  {LOCAL_DIR.resolve()}")
    print("\nNext steps:")
    print("  1. Record the commit hash above in DATA_CARD.md")
    print("  2. Inspect the downloaded files")
    print("  3. Run the labeling script (coming next)")


if __name__ == "__main__":
    main()
