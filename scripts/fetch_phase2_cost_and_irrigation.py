"""
Fetch official DES Cost of Cultivation PDFs/Excel index pages, Land Use/Irrigation index,
and parse DES APY HTML state codes into data/staging_phase2/.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data" / "staging_phase2"
STAGING.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}


def _get_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=45).read()


def main() -> None:
    targets = [
        ("Cost_Con.pdf", "https://desagri.gov.in/wp-content/uploads/2021/04/Cost_Con.pdf"),
        ("costofcultivation.pdf", "https://desagri.gov.in/wp-content/uploads/2021/04/costofcultivation.pdf"),
        ("des_comprehensive_cost_scheme.html", "https://desagri.gov.in/programs-schemes/comprehensive-scheme-for-studying-cost-of-cultivation-of-principal-crops-in-india/"),
        ("des_crop_complex_cat.html", "https://desagri.gov.in/document-report-category/crop-complex-for-the-year/"),
        ("des_land_use_cat.html", "https://desagri.gov.in/document-report-category/land-use-statistics-at-a-glance/"),
        ("des_farm_harvest_prices_cat.html", "https://desagri.gov.in/document-report-category/farm-harvest-prices-of-principle-crops-in-india/"),
    ]
    summary = {}
    for fname, url in targets:
        try:
            data = _get_bytes(url)
            (STAGING / fname).write_bytes(data)
            info = {"url": url, "bytes": len(data)}
            if fname.endswith(".html"):
                txt = data.decode("utf-8", errors="ignore")
                dl = sorted(set(re.findall(r'https?://[^"\'\s>]+\.(?:pdf|xlsx?|csv|zip)', txt, flags=re.I)))
                sub = sorted(set(re.findall(r'https://desagri\.gov\.in/document-report/[^"\'\s>]+', txt, flags=re.I)))
                info["file_links"] = dl[:25]
                info["report_pages"] = sub[:25]
            summary[fname] = info
            print(f"OK {fname}: {len(data)} bytes")
        except Exception as exc:
            summary[fname] = {"url": url, "error": str(exc)}
            print(f"ERR {fname}: {exc}")

    (STAGING / "des_cost_and_irrigation_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
