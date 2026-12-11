import json, re
from pathlib import Path
s = Path("data/staging_phase2")
for fn in ["des_cost_data_page.html", "des_cost_concept_page.html"]:
    html = (s / fn).read_text(encoding="utf-8", errors="ignore")
    hrefs = sorted(set(re.findall(r"""href=["']([^"']+)["']""", html)))
    rel = [h for h in hrefs if any(k in h.lower() for k in ["cost", "cultivation", "upload", "pdf", "xls", "doc", "cacp", "economic"])]
    print(f"=== {fn} relevant links ({len(rel)}) ===")
    for h in rel[:30]:
        print(" ", h)
