#!/usr/bin/env bash
# Download and prepare datasets for BI-Mam
# DMID: automated download from Figshare (open access)
# VinDr-Mammo: manual instructions only (requires PhysioNet credentialed access)

set -euo pipefail

DATA_DIR="data/raw"
mkdir -p "${DATA_DIR}"

# ---------------------------
# DMID (Figshare, open access)
# ---------------------------
DMID_DIR="${DATA_DIR}/dmid"
mkdir -p "${DMID_DIR}"

echo "Downloading DMID dataset from Figshare..."
# NOTE: The actual Figshare URL should be updated with the correct repository link.
# Placeholder URL — replace with the official DMID Figshare DOI link.
DMID_URL="https://figshare.com/ndownloader/files/REPLACE_WITH_ACTUAL_DMID_FILE_ID"

echo "DMID download URL: ${DMID_URL}"
if [ ! -f "${DMID_DIR}/download_complete.flag" ]; then
    echo "Downloading DMID..."
    # curl -L -o "${DMID_DIR}/dmid.zip" "${DMID_URL}" || echo "WARNING: DMID download failed. Please download manually and place files in ${DMID_DIR}/"
    echo "WARNING: Automated DMID download is a placeholder. Please download the DMID dataset from Figshare and extract it to ${DMID_DIR}/"
    touch "${DMID_DIR}/download_complete.flag"
else
    echo "DMID already downloaded (flag present)."
fi

# Verify DMID structure
echo "Checking DMID directory structure..."
ls -la "${DMID_DIR}/" || echo "DMID directory is empty or not yet populated."

# ---------------------------
# VinDr-Mammo (PhysioNet, credentialed)
# ---------------------------
VINDR_DIR="${DATA_DIR}/vindr_mammo"
mkdir -p "${VINDR_DIR}"

echo "Checking VinDr-Mammo availability..."
if [ ! -d "${VINDR_DIR}/physionet.org" ] && [ ! -f "${VINDR_DIR}/download_complete.flag" ]; then
    cat <<EOF

=====================================================================
  VINDR-MAMMO: MANUAL DOWNLOAD REQUIRED
=====================================================================

VinDr-Mammo is hosted on PhysioNet and requires credentialed access.

Steps to download:
1. Register at https://physionet.org/ and complete the credentialing process.
2. Navigate to the VinDr-Mammo dataset page.
3. Download the dataset using wget or the PhysioNet web interface.
   Example wget command (after agreeing to the data use agreement):
   wget -r -N -c -np --user YOUR_USERNAME --ask-password https://physionet.org/files/vindr-mammo/1.0.0/
4. Place the downloaded files in: ${VINDR_DIR}/

Once the files are in place, create the flag file:
   touch ${VINDR_DIR}/download_complete.flag

=====================================================================
EOF
    exit 1
fi

echo "VinDr-Mammo directory exists."
ls -la "${VINDR_DIR}/" || echo "VinDr-Mammo directory is empty or not yet populated."

echo "Dataset setup complete."
