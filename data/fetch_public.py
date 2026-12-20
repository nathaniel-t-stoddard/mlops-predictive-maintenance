"""Download NASA's CMAPSS turbofan degradation data (opt-in; about 12 MB) into data/public/cmapss.

Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data (NASA Ames Prognostics Center of
Excellence). Cite: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft
Engine Run-to-Failure Simulation", PHM08, Denver CO, Oct 2008. The page lists no license, so the data is
not committed; this script fetches it. Everything else in the repo runs on the synthetic generator.
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
OUT = Path(__file__).resolve().parent / "public" / "cmapss"
WANTED = {f"{kind}_FD00{i}.txt" for kind in ("train", "test", "RUL") for i in range(1, 5)}
MAX_BYTES = 50_000_000


def fetch() -> bytes:
    req = urllib.request.Request(URL, headers={"User-Agent": "mlops-predictive-maintenance/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed https URL
        data = resp.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        sys.exit("Download larger than expected; refusing to continue")
    return data


def extract(blob: bytes) -> list[str]:
    """Extract only the 12 known text files, by base name, so nothing can land outside OUT."""
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        members = {Path(m.filename).name: m for m in zf.infolist() if not m.is_dir()}
        # Some mirrors nest a second zip; open it the same way.
        inner = [m for name, m in members.items() if name.lower().endswith(".zip")]
        if not WANTED & members.keys() and inner:
            return extract(zf.read(inner[0]))
        for name in sorted(WANTED):
            m = members.get(name)
            if m is None:
                continue
            if m.file_size > MAX_BYTES:
                sys.exit(f"{name} is unexpectedly large")
            (OUT / name).write_bytes(zf.read(m))
            written.append(name)
    return written


def main() -> None:
    if all((OUT / n).exists() for n in WANTED):
        print(f"CMAPSS already in {OUT}")
        return
    blob = fetch()
    print(f"downloaded {len(blob):,} bytes, sha256 {hashlib.sha256(blob).hexdigest()}")
    written = extract(blob)
    missing = WANTED - set(written)
    if missing:
        sys.exit(f"missing from the archive: {sorted(missing)}")
    print(f"wrote {len(written)} files to {OUT}")


if __name__ == "__main__":
    main()
