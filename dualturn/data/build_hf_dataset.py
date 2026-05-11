"""
Final stage of the data pipeline: package the on-disk processed_npy directories
as HuggingFace dataset parquet shards and (optionally) publish them.

Pipeline position:
  process_otospeech / process_switchboard  (audio -> Mimi codes + raw VAD)
  add_start_end_labels                     (start/end transitions)
  relabel_context_aware                    (eot/hold/bot/bc)
  extract_mimi_features                    (continuous 512-dim Mimi features)
  create_splits                            (splits.json + switchboard_splits.json)
  build_hf_dataset                         <-- this script

Reads:
  data/{otospeech,switchboard}_processed_npy/<sid>/*.npy
  data/{splits.json, switchboard_splits.json}

Writes per-split zstd-compressed Parquet shards (~400 MB each), one row per full
conversation, plus README.md + splits.json, into <out-root>/{otospeech,switchboard}/.

The push is idempotent: existing data/*.parquet in the target repo are deleted
in the same commit that uploads the new shards (via `delete_patterns`), so
shard-count changes never leave stale files behind.

Usage:
  # Build only (no upload):
  python -m dualturn.data.build_hf_dataset --dataset both --out-root /tmp/hf_build

  # Build + push to a -staging repo (canonical untouched):
  python -m dualturn.data.build_hf_dataset --dataset oto --out-root /tmp/hf_build \\
      --push --repo-suffix=-staging

  # Build + replace canonical repos (irreversible — overwrites the live datasets):
  python -m dualturn.data.build_hf_dataset --dataset both --out-root /tmp/hf_build \\
      --push --confirm-overwrite

  # Smoke test on 5 sessions per split (no upload):
  python -m dualturn.data.build_hf_dataset --dataset oto --out-root /tmp/hf_build --limit 5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"

# Future-VAD bin edges (frames @ 12.5 Hz) -- must match losses.compute_fvad_targets
FVAD_BIN_EDGES = [3, 6, 12, 25]  # cumulative end-of-bin in frames: 240/480/960/2000 ms

PAPER_URL = "https://huggingface.co/papers/2603.08216"
GITHUB_URL = "https://github.com/anyreachai/dualturn"
MODEL_URL = "https://huggingface.co/anyreach-ai/dualturn-qwen2.5-mimi-0.5B"
CITATION_BIBTEX = """@misc{rajaa2026dualturnlearningturntakingdualchannel,
      title={DualTurn: Learning Turn-Taking from Dual-Channel Generative Speech Pretraining},
      author={Shangeth Rajaa},
      year={2026},
      eprint={2603.08216},
      archivePrefix={arXiv},
      primaryClass={eess.AS},
      url={https://arxiv.org/abs/2603.08216},
}"""

DATASETS = {
    "oto": dict(
        name="otospeech",
        processed_dir="otospeech_processed_npy",
        splits_path="splits.json",
        hf_repo="anyreach-ai/dualturn-otospeech-turn-taking",
        pretty_name="OtoSpeech Turn-Taking",
        source_citation_md=(
            "If you use this dataset, please also cite the source corpus "
            "[otoearth/otoSpeech-full-duplex-280h]"
            "(https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h):\n\n"
            "```bibtex\n"
            "@misc{otoSpeech-full-duplex-280h,\n"
            "  title        = {otoSpeech-full-duplex-280h: Full-Duplex Conversational Speech Dataset},\n"
            "  author       = {otoearth},\n"
            "  year         = {2025},\n"
            "  howpublished = {\\url{https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h}},\n"
            "  note         = {License: CC BY 4.0}\n"
            "}\n"
            "```"
        ),
    ),
    "swb": dict(
        name="switchboard",
        processed_dir="switchboard_processed_npy",
        splits_path="switchboard_splits.json",
        hf_repo="anyreach-ai/dualturn-switchboard-turn-taking",
        pretty_name="Switchboard Turn-Taking",
        source_citation_md=(
            "The audio is from the **Switchboard-1 Release 2** corpus "
            "([LDC97S62](https://catalog.ldc.upenn.edu/LDC97S62)). If you use this "
            "dataset please also cite the original Switchboard paper:\n\n"
            "```bibtex\n"
            "@inproceedings{godfrey1992switchboard,\n"
            "  title     = {{SWITCHBOARD}: Telephone speech corpus for research and development},\n"
            "  author    = {Godfrey, John J. and Holliman, Edward C. and McDaniel, Jane},\n"
            "  booktitle = {Proceedings of ICASSP-92: IEEE International Conference on Acoustics, Speech, and Signal Processing},\n"
            "  volume    = {1},\n"
            "  pages     = {517--520},\n"
            "  year      = {1992},\n"
            "  publisher = {IEEE},\n"
            "  doi       = {10.1109/ICASSP.1992.225858}\n"
            "}\n"
            "```\n\n"
            "Audio access requires an LDC license (catalog LDC97S62). This dataset only "
            "redistributes per-frame Mimi codes, Mimi encoder features, and turn-taking labels "
            "derived from those recordings; the raw audio is not included."
        ),
    ),
}

CH_1D_KEYS = ["vad", "eot", "hold", "bot", "bc"]

SCHEMA = pa.schema([
    ("session_id",    pa.string()),
    ("dataset",       pa.string()),
    ("duration_s",    pa.float32()),
    ("num_frames",    pa.int32()),
    ("codes_ch0",     pa.list_(pa.int16())),
    ("codes_ch1",     pa.list_(pa.int16())),
    ("mimi_feat_ch0", pa.list_(pa.float16())),
    ("mimi_feat_ch1", pa.list_(pa.float16())),
    ("vad_ch0",       pa.list_(pa.int8())),
    ("vad_ch1",       pa.list_(pa.int8())),
    ("eot_ch0",       pa.list_(pa.int8())),
    ("eot_ch1",       pa.list_(pa.int8())),
    ("hold_ch0",      pa.list_(pa.int8())),
    ("hold_ch1",      pa.list_(pa.int8())),
    ("bot_ch0",       pa.list_(pa.int8())),
    ("bot_ch1",       pa.list_(pa.int8())),
    ("bc_ch0",        pa.list_(pa.int8())),
    ("bc_ch1",        pa.list_(pa.int8())),
    ("fvad_ch0",      pa.list_(pa.float32())),
    ("fvad_ch1",      pa.list_(pa.float32())),
])


def compute_fvad(vad: np.ndarray, bin_edges=FVAD_BIN_EDGES) -> np.ndarray:
    """[T, num_bins] soft FVAD targets -- mirrors losses.compute_fvad_targets exactly.

    bin i covers frames (prev_edge, edge]; value is the mean VAD over that future window.
    Frames within bin_edges[-1] of the end of the conversation get zeros (no lookahead).
    """
    T = len(vad)
    nb = len(bin_edges)
    out = np.zeros((T, nb), dtype=np.float32)
    max_off = bin_edges[-1]
    valid_T = T - max_off
    if valid_T <= 0:
        return out
    pad = np.concatenate(([0.0], vad.astype(np.float32)))
    cs = np.cumsum(pad)
    idx = np.arange(valid_T)
    prev = 0
    for b, edge in enumerate(bin_edges):
        start_off = prev + 1
        bin_size = edge - start_off + 1
        out[:valid_T, b] = (cs[idx + edge + 1] - cs[idx + start_off]) / bin_size
        prev = edge
    return out


def load_session(session_dir: Path, dataset_name: str):
    """Read all per-channel arrays for one session, compute FVAD, return record dict.

    Returns None if any required array is missing.
    """
    metafile = session_dir / "metadata.json"
    if not metafile.exists():
        return None
    meta = json.loads(metafile.read_text())

    required = ["codes_ch0.npy", "codes_ch1.npy",
                "mimi_feat_ch0.npy", "mimi_feat_ch1.npy",
                "vad_ch0.npy", "vad_ch1.npy"]
    if any(not (session_dir / r).exists() for r in required):
        return None

    rec = {"session_id": session_dir.name, "dataset": dataset_name}

    for ch in ("ch0", "ch1"):
        codes = np.load(session_dir / f"codes_{ch}.npy").astype(np.int16)
        feat  = np.load(session_dir / f"mimi_feat_{ch}.npy").astype(np.float16)
        T_ch = min(codes.shape[0], feat.shape[0])
        codes = codes[:T_ch]
        feat  = feat[:T_ch]
        rec[f"codes_{ch}"]     = codes.reshape(-1)
        rec[f"mimi_feat_{ch}"] = feat.reshape(-1)

        for key in CH_1D_KEYS:
            p = session_dir / f"{key}_{ch}.npy"
            arr = np.load(p).astype(np.int8) if p.exists() else np.zeros(T_ch, dtype=np.int8)
            if len(arr) >= T_ch:
                arr = arr[:T_ch]
            else:
                arr = np.concatenate([arr, np.zeros(T_ch - len(arr), dtype=np.int8)])
            rec[f"{key}_{ch}"] = arr

        rec[f"fvad_{ch}"] = compute_fvad(rec[f"vad_{ch}"]).reshape(-1)

    T = rec["codes_ch0"].shape[0] // 8
    rec["duration_s"] = np.float32(meta.get("duration_s", T / 12.5))
    rec["num_frames"] = np.int32(T)
    return rec


def write_shards(record_iter, out_dir: Path, split: str,
                 target_uncompressed_bytes: int = 400_000_000):
    """Stream records into per-split parquet shards. Returns # shards written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buffered, accum, shard = [], 0, 0

    def flush():
        nonlocal buffered, accum, shard
        if not buffered:
            return
        cols = {name: [] for name in SCHEMA.names}
        for r in buffered:
            for name in cols:
                cols[name].append(r[name])
        table = pa.Table.from_pydict(cols, schema=SCHEMA)
        out_path = out_dir / f"{split}-{shard:05d}.parquet"
        pq.write_table(table, out_path, compression="zstd", compression_level=3)
        sz_mb = out_path.stat().st_size / 1e6
        print(f"  [{split}] shard {shard:05d}: {len(buffered)} rows, {sz_mb:.1f} MB")
        buffered = []
        accum = 0
        shard += 1

    for rec in record_iter:
        buffered.append(rec)
        accum += sum(v.nbytes for v in rec.values() if isinstance(v, np.ndarray))
        if accum >= target_uncompressed_bytes:
            flush()
    flush()
    return shard


def build_dataset(key: str, data_root: Path, out_root: Path, limit=None) -> Path:
    cfg = DATASETS[key]
    src = data_root / cfg["processed_dir"]
    splits_path = data_root / cfg["splits_path"]
    if not src.exists():
        raise FileNotFoundError(f"Processed dir not found: {src}")
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")

    splits_data = json.loads(splits_path.read_text())
    splits_map = splits_data["splits"]
    sessions_without_audio = set(splits_data.get("sessions_without_audio", []))

    out_dir = out_root / cfg["name"]
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    by_split = {"train": [], "val": [], "test": []}
    missing_on_disk = 0
    for sid, sp in splits_map.items():
        if sp not in by_split:
            continue
        if sid in sessions_without_audio:
            continue
        if (src / sid).exists():
            by_split[sp].append(sid)
        else:
            missing_on_disk += 1

    if limit is not None:
        for sp in by_split:
            by_split[sp] = by_split[sp][:limit]

    print(f"\n=== {cfg['name']} ===")
    print(f"  Source: {src}")
    print(f"  Splits: train={len(by_split['train'])} val={len(by_split['val'])} test={len(by_split['test'])}")
    if missing_on_disk:
        print(f"  Note: {missing_on_disk} sessions in splits.json missing on disk (skipped)")

    total_dur_s = 0.0
    n_total = sum(len(v) for v in by_split.values())
    n_skipped = 0

    for split, sids in by_split.items():
        if not sids:
            continue
        print(f"\n  Building {split} ({len(sids)} sessions)...")
        pbar = tqdm(sids, desc=f"{cfg['name']}/{split}", unit="sess")

        def gen():
            nonlocal total_dur_s, n_skipped
            for sid in pbar:
                rec = load_session(src / sid, cfg["name"])
                if rec is None:
                    pbar.write(f"  skip {sid}: missing required arrays")
                    n_skipped += 1
                    continue
                total_dur_s += float(rec["duration_s"])
                yield rec
        write_shards(gen(), data_dir, split)

    (out_dir / "splits.json").write_text(splits_path.read_text())
    write_readme(out_dir, cfg, {sp: len(v) for sp, v in by_split.items()}, total_dur_s)
    print(f"\n  Built {n_total - n_skipped}/{n_total} sessions, "
          f"{total_dur_s/3600:.1f} h. Output: {out_dir}")
    return out_dir


def write_readme(out_dir: Path, cfg: dict, counts: dict, total_dur_s: float):
    data_files_lines = []
    for sp in ("train", "val", "test"):
        if counts.get(sp, 0) > 0:
            data_files_lines.append(f"      - split: {sp}\n        path: data/{sp}-*.parquet")
    data_files_yaml = "\n".join(data_files_lines)
    splits_md = "\n".join(f"| {sp} | {n} |" for sp, n in counts.items() if n)

    md = f"""---
license: other
task_categories:
  - audio-classification
language:
  - en
tags:
  - turn-taking
  - conversation
  - speech
  - mimi
  - vad
pretty_name: {cfg["pretty_name"]}
configs:
  - config_name: default
    data_files:
{data_files_yaml}
---

# {cfg["pretty_name"]}

Official **DualTurn** release of the {cfg["name"]} corpus, with per-frame turn-taking labels and
Mimi speech codec features. Each row is one full conversation. Frame rate **12.5 Hz** (80 ms per frame).

- Paper: [DualTurn: Learning Turn-Taking from Dual-Channel Generative Speech Pretraining]({PAPER_URL})
- Training code: [{GITHUB_URL.replace('https://', '')}]({GITHUB_URL})
- Model checkpoint: [{MODEL_URL.replace('https://huggingface.co/', '')}]({MODEL_URL})

## Splits

| Split | Sessions |
|-------|----------|
{splits_md}

Total audio: **{total_dur_s/3600:.1f} hours**. `splits.json` in the repo root maps every session ID
to its split -- these are the exact train/val/test splits used for all experiments in the paper.

```python
from huggingface_hub import hf_hub_download
import json
path = hf_hub_download("{cfg["hf_repo"]}", "splits.json", repo_type="dataset")
splits = json.load(open(path))
print(splits["split_counts"])
```

## Features

All multi-dim arrays are stored as flat lists (row-major); reshape with `num_frames`.

| Column | Shape | dtype | Description |
|--------|-------|-------|-------------|
| `session_id` | -- | str | Unique session identifier |
| `dataset` | -- | str | Source corpus name |
| `duration_s` | -- | float32 | Conversation duration (seconds) |
| `num_frames` | -- | int32 | T -- total frames at 12.5 Hz |
| `codes_ch0` / `codes_ch1` | [T*8] | int16 | Mimi RVQ codes, reshape to (T, 8) |
| `mimi_feat_ch0` / `mimi_feat_ch1` | [T*512] | float16 | Mimi continuous embeddings, reshape to (T, 512) |
| `vad_ch0` / `vad_ch1` | [T] | int8 | Cleaned binary VAD per channel |
| `eot_ch0` / `eot_ch1` | [T] | int8 | End-of-Turn label (sparse) |
| `hold_ch0` / `hold_ch1` | [T] | int8 | Within-turn hold/pause (sparse) |
| `bot_ch0` / `bot_ch1` | [T] | int8 | Beginning-of-Turn (sparse) |
| `bc_ch0` / `bc_ch1` | [T] | int8 | Backchannel (sparse) |
| `fvad_ch0` / `fvad_ch1` | [T*4] | float32 | Future-VAD soft targets at 240/480/960/2000 ms |

Event labels (`eot`, `hold`, `bot`, `bc`) are sparse binary: 0 everywhere except at event frames.

## Loading

```python
import numpy as np
from datasets import load_dataset

ds = load_dataset("{cfg["hf_repo"]}")
s = ds["val"][0]
T = s["num_frames"]

codes_ch0 = np.array(s["codes_ch0"], dtype=np.int16).reshape(T, 8)
mimi_ch0  = np.array(s["mimi_feat_ch0"], dtype=np.float16).reshape(T, 512)
fvad_ch0  = np.array(s["fvad_ch0"], dtype=np.float32).reshape(T, 4)
vad_ch0   = np.array(s["vad_ch0"], dtype=np.int8)
eot_ch0   = np.array(s["eot_ch0"], dtype=np.int8)
```

## Label definitions

| Label | Meaning |
|-------|---------|
| **EOT** | End-of-Turn: speech offset where the other speaker takes the floor within 4 s |
| **HOLD** | Within-turn pause: speech offset where the same speaker resumes (no handover) |
| **BOT** | Beginning-of-Turn: speech onset (>=1 s) following the other speaker |
| **BC** | Backchannel: isolated utterance <=1 s with >=1 s silence before and after |
| **VAD** | Voice Activity Detection -- binary speech presence per frame |
| **FVAD** | Future VAD -- mean voice activity over 4 future horizons (240/480/960/2000 ms) |

## Authors

- [Shangeth Rajaa](https://github.com/shangeth) -- Senior ML Research Scientist, Anyreach AI

## Citation

This dataset was used for all training and evaluation in the DualTurn paper. `splits.json`
contains the exact train/val/test splits used in the paper.

**Paper:** [DualTurn: Learning Turn-Taking from Dual-Channel Generative Speech Pretraining]({PAPER_URL})

```bibtex
{CITATION_BIBTEX}
```

{cfg["source_citation_md"]}
"""
    (out_dir / "README.md").write_text(md)


def push_dataset(out_dir: Path, repo_id: str, message: str):
    """Idempotent push: deletes any existing data/*.parquet in the repo and uploads
    the local shards in a single commit. This prevents shard-count changes from
    leaving stale parquets behind (the bug that caused legacy 1/3-truncated files
    to coexist with rebuilt data during the May 2026 rollout)."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        delete_patterns=["data/*.parquet"],
    )


def verify_built(out_dir: Path, data_root: Path, dataset_name: str, n_per_split: int = 2):
    """Round-trip check: read a few rows back from parquet and compare to disk."""
    cfg = DATASETS[dataset_name]
    src = data_root / cfg["processed_dir"]
    failures = []
    for sp in ("train", "val", "test"):
        shards = sorted((out_dir / "data").glob(f"{sp}-*.parquet"))
        if not shards:
            continue
        tbl = pq.read_table(shards[0])
        for i in range(min(n_per_split, tbl.num_rows)):
            row = {k: tbl.column(k)[i].as_py() for k in tbl.column_names}
            sid = row["session_id"]; T = row["num_frames"]
            sdir = src / sid
            for key in ["vad_ch0", "vad_ch1", "eot_ch0", "eot_ch1",
                        "hold_ch0", "hold_ch1", "bot_ch0", "bot_ch1",
                        "bc_ch0", "bc_ch1"]:
                pq_arr = np.asarray(row[key], dtype=np.int8)
                disk = np.load(sdir / f"{key}.npy").astype(np.int8)
                if not np.array_equal(pq_arr, disk):
                    failures.append(f"{sid}:{key}")
            for key, D in [("codes_ch0", 8), ("codes_ch1", 8)]:
                pq_arr = np.asarray(row[key], dtype=np.int16).reshape(T, D)
                disk = np.load(sdir / f"{key}.npy").astype(np.int16)
                if not np.array_equal(pq_arr, disk):
                    failures.append(f"{sid}:{key}")
    if failures:
        print(f"  VERIFY FAILED: {len(failures)} mismatches, first 5: {failures[:5]}")
        return False
    print(f"  VERIFY OK ({n_per_split} rows/split round-tripped exact)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dataset", choices=["oto", "swb", "both"], default="both")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help="Parent of {otospeech,switchboard}_processed_npy/")
    ap.add_argument("--out-root", type=Path, default=Path("/tmp/hf_build"))
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap sessions per split for smoke testing")
    ap.add_argument("--verify", action="store_true",
                    help="Round-trip a sample row per split against disk")
    ap.add_argument("--push", action="store_true",
                    help="Upload built dataset to HF after building")
    ap.add_argument("--repo-suffix", default="",
                    help="Suffix to append to canonical HF repo name (e.g. =-staging)")
    ap.add_argument("--confirm-overwrite", action="store_true",
                    help="Required to push to the canonical (un-suffixed) repos")
    ap.add_argument("--commit-message", default=None)
    args = ap.parse_args()

    keys = ["oto", "swb"] if args.dataset == "both" else [args.dataset]
    built = []
    for k in keys:
        out = build_dataset(k, args.data_root, args.out_root, limit=args.limit)
        built.append((k, out))

    if args.verify:
        all_ok = True
        for k, out in built:
            print(f"\nVerifying {k} ...")
            if not verify_built(out, args.data_root, k):
                all_ok = False
        if not all_ok:
            print("\nVerify failed -- refusing to push.")
            sys.exit(2)

    if not args.push:
        print("\nDone (build only). To push:")
        print("   ... --push --repo-suffix=-staging       # safe dry-run repo")
        print("   ... --push --confirm-overwrite          # REPLACES canonical repos")
        return

    msg = args.commit_message or "Rebuild from on-disk processed_npy via build_hf_dataset.py"
    for k, out in built:
        cfg = DATASETS[k]
        repo_id = cfg["hf_repo"] + args.repo_suffix
        is_canonical = (args.repo_suffix == "")
        if is_canonical and not args.confirm_overwrite:
            print(f"\nRefusing to push to canonical repo {repo_id} without --confirm-overwrite")
            continue
        print(f"\nPushing {out} -> {repo_id} ...")
        push_dataset(out, repo_id, msg)
        print(f"  Done: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
