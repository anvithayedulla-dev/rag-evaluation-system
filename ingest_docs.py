"""
Download free public documents and place them in the correct data/ directories.

Sources (all public domain / freely available):
- SEC: EDGAR full-text search API
- CFPB: Consumer Financial Protection Bureau public data
- Policy: Federal Register / government publications
"""

import logging
import os
from pathlib import Path

import requests

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

DOCS = {
    "sec": [
        # Apple 10-K 2023 (public EDGAR filing)
        (
            "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm",
            "apple_10k_2023.htm",
        ),
    ],
    "cfpb": [
        # CFPB Annual Report 2023 (public PDF)
        (
            "https://files.consumerfinance.gov/f/documents/cfpb_annual-report_2023.pdf",
            "cfpb_annual_report_2023.pdf",
        ),
    ],
    "policy": [
        # FFIEC BSA/AML Examination Manual (public policy PDF)
        (
            "https://www.ffiec.gov/press/PDF/FFIEC_BSA_AML_Exam_Manual.pdf",
            "ffiec_bsa_aml_manual.pdf",
        ),
    ],
}


def download_file(url: str, dest: Path) -> bool:
    if dest.exists():
        logger.info("Already exists: %s", dest)
        return True
    try:
        logger.info("Downloading %s → %s", url, dest)
        resp = requests.get(url, timeout=60, stream=True,
                            headers={"User-Agent": "RAG-Eval-Research/1.0"})
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        logger.info("Saved %d bytes → %s", len(resp.content), dest)
        return True
    except Exception as e:
        logger.error("Failed to download %s: %s", url, e)
        return False


def main():
    for doc_type, files in DOCS.items():
        dest_dir = Path("data") / doc_type
        dest_dir.mkdir(parents=True, exist_ok=True)
        for url, filename in files:
            download_file(url, dest_dir / filename)

    print("\n✅ Document download complete.")
    print("Place additional PDFs in data/sec/, data/cfpb/, data/policy/")
    print("Then run: python run_experiment.py")


if __name__ == "__main__":
    main()
