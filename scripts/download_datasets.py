#!/usr/bin/env python3
"""Download and prepare datasets for BI-Mam.

Cross-platform: works on Windows, Linux, and macOS.
"""

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import requests


DATA_DIR = Path("data/raw")


def download_with_progress(url: str, dest: Path):
    """Download a file with progress bar."""
    from tqdm import tqdm

    class TqdmUpTo(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    with TqdmUpTo(unit="B", unit_scale=True, desc=dest.name) as t:
        urlretrieve(url, filename=str(dest), reporthook=t.update_to)


def setup_dmid():
    """Download DMID from Figshare (open access)."""
    dmid_dir = DATA_DIR / "dmid"
    dmid_dir.mkdir(parents=True, exist_ok=True)
    flag = dmid_dir / "download_complete.flag"

    if flag.exists():
        print("DMID already downloaded (flag present).")
        return True

    # DMID Figshare URL (placeholder — replace with actual DOI link when known)
    # As of the paper, DMID is hosted on Figshare. Update this URL with the correct repository link.
    DMID_URL = os.environ.get("DMID_URL", "https://figshare.com/ndownloader/files/REPLACE_WITH_DMID_FILE_ID")
    
    if "REPLACE_WITH" in DMID_URL:
        print("WARNING: DMID download URL is a placeholder.")
        print("Please download DMID manually from Figshare and extract to:")
        print(f"  {dmid_dir.absolute()}")
        print("Then create the flag file:")
        print(f"  python -c \"open(r'{flag}', 'w').close()\"")
        return False

    try:
        zip_path = dmid_dir / "dmid.zip"
        print(f"Downloading DMID from {DMID_URL}...")
        download_with_progress(DMID_URL, zip_path)
        
        print("Extracting DMID...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dmid_dir)
        zip_path.unlink()
        
        flag.touch()
        print("DMID download complete.")
        return True
    except Exception as e:
        print(f"DMID download failed: {e}")
        return False


def setup_vindr_mammo():
    """Check VinDr-Mammo availability (requires manual download from PhysioNet)."""
    vindr_dir = DATA_DIR / "vindr_mammo"
    vindr_dir.mkdir(parents=True, exist_ok=True)
    flag = vindr_dir / "download_complete.flag"

    if flag.exists():
        print("VinDr-Mammo already downloaded (flag present).")
        return True

    print("\n" + "=" * 70)
    print("  VINDR-MAMMO: MANUAL DOWNLOAD REQUIRED")
    print("=" * 70)
    print("""
VinDr-Mammo is hosted on PhysioNet and requires credentialed access.

Steps to download:
1. Register at https://physionet.org/ and complete the credentialing process.
2. Navigate to the VinDr-Mammo dataset page.
3. Download the dataset using wget or the PhysioNet web interface.
   Example wget command (after agreeing to the data use agreement):
   wget -r -N -c -np --user YOUR_USERNAME --ask-password https://physionet.org/files/vindr-mammo/1.0.0/
4. Place the downloaded files in:
   """ + str(vindr_dir.absolute()) + """

Once the files are in place, create the flag file:
   python -c "open(r'""" + str(flag) + """', 'w').close()"
""")
    print("=" * 70 + "\n")
    return False


def main():
    parser = argparse.ArgumentParser(description="Download BI-Mam datasets")
    parser.add_argument("--dataset", choices=["dmid", "vindr_mammo", "all"], default="all", help="Which dataset to download")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.dataset in ("dmid", "all"):
        results["dmid"] = setup_dmid()
    if args.dataset in ("vindr_mammo", "all"):
        results["vindr_mammo"] = setup_vindr_mammo()

    print("\nDataset setup results:")
    for name, ok in results.items():
        status = "OK" if ok else "NEEDS_MANUAL_SETUP"
        print(f"  {name}: {status}")


if __name__ == "__main__":
    main()
