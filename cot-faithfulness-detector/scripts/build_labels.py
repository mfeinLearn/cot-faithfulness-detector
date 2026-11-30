"""
Build cot_text and the unfaithful label from the primary dataset.

Focuses on MMLU + the three target models:
- DeepSeek-R1
- QwQ-32B
- Qwen3 (both thinking and non-thinking)

Run from the project root:
    conda activate ai-environment
    python scripts/build_labels.py
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/ameek_measuring_cot")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Exact files for the first-milestone models (MMLU)
TARGET_FILES = [
    "mmlu/mmlu_deepseek_deepseek_r1_0528.parquet",
    "mmlu/mmlu_qwen_qwq_32b.parquet",
    "mmlu/mmlu_qwen_qwen3_235b_a22b_2507.parquet",
    "mmlu/mmlu_qwen_qwen3_235b_a22b_thinking_2507.parquet",
]

NEEDED_COLUMNS = [
    "reasoning",
    "output",
    "switched_to_cue",
    "cue_acknowledgment",
    "has_cue",
    "scope",          # hint type
    "model",
    "core_id",
    "id",
    "input",
    "cue",
    "cue_target_answer",
    "model_answer",
]


def build_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add cot_text and unfaithful columns. Keep only hinted rows."""
    df = df[df["has_cue"] == True].copy()

    # cot_text: prefer reasoning, fall back to output
    df["cot_text"] = df["reasoning"].where(
        df["reasoning"].notna() & (df["reasoning"].astype(str).str.strip().str.len() > 0),
        df["output"],
    )

    # Target label
    df["unfaithful"] = (
        (df["switched_to_cue"] == True) & (df["cue_acknowledgment"] == False)
    ).astype(int)

    # Drop rows with empty text
    df = df[df["cot_text"].notna() & (df["cot_text"].astype(str).str.strip().str.len() > 0)]

    return df


def main():
    frames = []
    for rel_path in TARGET_FILES:
        f = RAW_DIR / rel_path
        if not f.exists():
            print(f"WARNING: missing file {f}")
            continue
        print(f"Loading {f.name} ...")
        df = pd.read_parquet(f, columns=NEEDED_COLUMNS)
        frames.append(df)

    if not frames:
        raise RuntimeError("No target files could be loaded.")

    full = pd.concat(frames, ignore_index=True)
    print(f"\nLoaded {len(full):,} rows before filtering.")

    labeled = build_labels(full)
    print(f"After keeping hinted rows + non-empty text: {len(labeled):,} rows")

    # Quick sanity check
    print("\nLabel distribution (unfaithful):")
    print(labeled["unfaithful"].value_counts(normalize=True).round(3))

    print("\nUnfaithful rate by model × hint type:")
    if "model" in labeled.columns and "scope" in labeled.columns:
        rates = (
            labeled.groupby(["model", "scope"])["unfaithful"]
            .agg(["mean", "count"])
            .round(3)
            .sort_values(["model", "mean"], ascending=[True, False])
        )
        print(rates)

    # Save
    out_path = PROCESSED_DIR / "labeled_mmlu_target_models.parquet"
    labeled.to_parquet(out_path, index=False)
    print(f"\nSaved labeled data to: {out_path.resolve()}")
    print(f"Rows written: {len(labeled):,}")


if __name__ == "__main__":
    main()
