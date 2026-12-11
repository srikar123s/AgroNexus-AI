"""
Phase 2 Data Staging & Verification Script (Isolated into data/staging_phase2/).
Does NOT touch any Phase 1 production files, models, or ranking code.
"""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import http.cookiejar

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data" / "staging_phase2"
STAGING.mkdir(parents=True, exist_ok=True)


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_td = False
        self.in_th = False
        self.in_tr = False
        self.rows: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.in_tr = True
            self.cur_row = []
        elif tag in ("td", "th") and self.in_tr:
            self.in_td = True
            self.cur_cell = []

    def handle_data(self, data: str) -> None:
        if self.in_td:
            self.cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.in_td:
            self.in_td = False
            txt = " ".join("".join(self.cur_cell).split())
            self.cur_row.append(txt)
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if self.cur_row:
                self.rows.append(self.cur_row)


def fetch_des_apy_sample() -> None:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [
        ("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
        ("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
    ]

    url = "https://data.desagri.gov.in/website/crops-apy-report-web"
    html = opener.open(url, timeout=30).read().decode("utf-8", errors="ignore")
    m = re.search(r'id="hdnrltoken"[^>]*value="([^"]+)"', html)
    token = m.group(1) if m else ""
    if not token:
        print("DES APY: CSRF token not found")
        return

    # State 28 = Andhra Pradesh, Years 2016..2022
    form = urllib.parse.urlencode([
        ("reportformat", "horizontal_crop_vertical_year"),
        ("fltrstates[]", "28"),
        ("fltrdistricts[]", "all"),
        ("fltrcrops[]", ""),
        ("fltrseason[]", ""),
        ("fltrstartyear", "2016"),
        ("fltrendyear", "2022"),
        ("fltrrptformat", "exl"),
        ("_token", token),
    ]).encode("utf-8")

    req = urllib.request.Request(
        "https://data.desagri.gov.in/report/crop/horizontal_crop_vertical_year",
        data=form,
        headers={
            "X-Requested-With": "XMLHttpRequest",
            "Referer": url,
            "Origin": "https://data.desagri.gov.in",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        },
    )
    resp = opener.open(req, timeout=60).read().decode("utf-8", errors="ignore")
    (STAGING / "des_apy_ap_2016_2022_sample.html").write_text(resp, encoding="utf-8")

    parser = _TableParser()
    parser.feed(resp)
    (STAGING / "des_apy_ap_2016_2022_parsed.json").write_text(json.dumps(parser.rows[:25], indent=2), encoding="utf-8")
    print(f"DES APY AP sample saved: {len(resp)} bytes, parsed rows={len(parser.rows)}")


def fetch_upag_openapi() -> None:
    req = urllib.request.Request(
        "https://data.upag.gov.in/api/v1/openapi.json",
        headers={"User-Agent": "Mozilla/5.0 AgroNexus-Phase2-Audit"},
    )
    raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    (STAGING / "upag_openapi.json").write_text(raw, encoding="utf-8")
    spec = json.loads(raw)
    print(f"UPAg OpenAPI saved: title={spec.get('info', {}).get('title')}, paths={list(spec.get('paths', {}).keys())}")


def fetch_des_cost_links() -> None:
    for slug, out_name in [
        ("cost-of-cultivation-production-related-data", "des_cost_data_page.html"),
        ("cost-concept-cost-of-cultivation-production", "des_cost_concept_page.html"),
    ]:
        u = f"https://desagri.gov.in/document-report/{slug}/"
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 AgroNexus-Phase2-Audit"})
            raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
            (STAGING / out_name).write_text(raw, encoding="utf-8")
            links = sorted(set(re.findall(r'https?://[^"\'\s>]+\.(?:pdf|xlsx?|csv|zip)', raw, flags=re.I)))
            (STAGING / f"{out_name}.links.json").write_text(json.dumps(links, indent=2), encoding="utf-8")
            print(f"{u} -> {len(raw)} bytes, {len(links)} downloadable links")
        except Exception as e:
            print(f"{u} -> ERROR: {e}")


if __name__ == "__main__":
    for fn in (fetch_des_apy_sample, fetch_upag_openapi, fetch_des_cost_links):
        try:
            fn()
        except Exception as exc:
            print(f"{fn.__name__} ERROR: {exc}")
