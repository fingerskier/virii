"""Data acquisition with provenance hashing (PLAN.md Phase 1).

Fetches the three real sources — ICTV VMR (taxonomy + genome composition →
Baltimore), Virus-Host DB (host domain), and RefSeq viral genomes (FASTA) — caches
them under ``data/raw``, and records a content hash + download date in
``data/MANIFEST.json`` for reproducibility. Network errors retry with exponential
backoff.

Data itself is gitignored; only ``data/MANIFEST.json`` is committed. URLs drift
between releases, so each is overridable via argument/config. This module is *not*
exercised by unit tests (it needs network); the synthetic fixture covers the
label/split/model code paths offline.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# Best-known stable defaults (update per release as needed).
VIRUSHOSTDB_URL = "https://www.genome.jp/ftp/db/virushostdb/virushostdb.tsv"
# ICTV VMR: the landing page is https://ictv.global/vmr ; the spreadsheet URL
# changes every Master Species List. Override --vmr-url for the current release.
VMR_URL_DEFAULT = "https://ictv.global/sites/default/files/VMR/VMR_MSL39.v4.20250714.xlsx"
# RefSeq viral genomic FASTA shards.
REFSEQ_VIRAL_BASE = "https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/"
REFSEQ_VIRAL_SHARDS = [
    "viral.1.1.genomic.fna.gz",
    "viral.2.1.genomic.fna.gz",
    "viral.3.1.genomic.fna.gz",
    "viral.4.1.genomic.fna.gz",
]


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_file(
    url: str, dest: Path, *, retries: int = 4, timeout: int = 120, force: bool = False
) -> Path:
    """Download with exponential backoff; skip if already present (unless force)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                tmp.replace(dest)
            return dest
        except Exception as e:  # network/HTTP errors → retry
            last_err = e
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
    raise RuntimeError(f"failed to download {url}: {last_err}")


def _manifest_entry(url: str, path: Path) -> dict:
    return {
        "url": url,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
    }


def update_manifest(data_dir: Path, key: str, entry: dict) -> Path:
    """Merge one provenance entry into data/MANIFEST.json."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "MANIFEST.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}
    manifest[key] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest_path


def download_all(
    *,
    data_dir: str | Path = "data",
    raw_dir: str | Path = "data/raw",
    vmr_url: str = VMR_URL_DEFAULT,
    virushostdb_url: str = VIRUSHOSTDB_URL,
    refseq_shards: list[str] | None = None,
    skip_refseq: bool = False,
    force: bool = False,
) -> dict:
    """Fetch all sources, hash them, and update the provenance manifest."""
    data_dir = Path(data_dir)
    raw_dir = Path(raw_dir)
    fasta_dir = raw_dir / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    vmr_path = download_file(vmr_url, raw_dir / "vmr.xlsx", force=force)
    update_manifest(data_dir, "ictv_vmr", _manifest_entry(vmr_url, vmr_path))
    results["ictv_vmr"] = {"path": str(vmr_path)}

    vh_path = download_file(virushostdb_url, raw_dir / "virushostdb.tsv", force=force)
    update_manifest(data_dir, "virushostdb", _manifest_entry(virushostdb_url, vh_path))
    results["virushostdb"] = {"path": str(vh_path)}

    if not skip_refseq:
        shards = refseq_shards or REFSEQ_VIRAL_SHARDS
        shard_entries = []
        for shard in shards:
            url = REFSEQ_VIRAL_BASE + shard
            try:
                p = download_file(url, fasta_dir / shard, force=force)
                update_manifest(data_dir, f"refseq:{shard}", _manifest_entry(url, p))
                shard_entries.append(str(p))
            except RuntimeError as e:
                shard_entries.append(f"FAILED: {e}")
        results["refseq_viral"] = {"shards": shard_entries}
    return results
