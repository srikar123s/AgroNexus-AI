"""Administrative normalization, seasonal mapping, and unit-safe cleaning."""
from __future__ import annotations

import math
import re
from datetime import date

import numpy as np
import pandas as pd

STATE_ALIASES: dict[str, str] = {
    "andamanandnicobarisland": "andamanandnicobarislands",
    "andamanandnicobarislands": "andamanandnicobarislands",
    "andamannicobarisland": "andamanandnicobarislands",
    "andamannicobarislands": "andamanandnicobarislands",
    "arunanchalpradesh": "arunachalpradesh",
    "dadraandnagarhaveli": "dadraandnagarhavelianddamananddiu",
    "dadraandnagarhavellianddamananddiu": "dadraandnagarhavelianddamananddiu",
    "dadranagarhaveli": "dadraandnagarhavelianddamananddiu",
    "dadranagarhavellianddamandiu": "dadraandnagarhavelianddamananddiu",
    "dadranagarhavelianddamandiu": "dadraandnagarhavelianddamananddiu",
    "damananddiu": "dadraandnagarhavelianddamananddiu",
    "jammukashmir": "jammuandkashmir",
    "jammuandkashmir": "jammuandkashmir",
    "nctofdelhi": "delhi",
    "orissa": "odisha",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
    "chattisgarh": "chhattisgarh",
    "telengana": "telangana",
}

# Verified 1-to-1 district spelling variants or renames (state_norm, raw_district_norm) -> canonical_district_norm.
# Districts that underwent boundary splits (e.g. Bardhaman -> Purba/Paschim, East Godavari -> Kakinada/Konaseema)
# are intentionally NOT merged automatically and are tracked separately in BOUNDARY_REVIEW_DISTRICTS.
DISTRICT_SYNONYMS: dict[tuple[str, str], tuple[str, ...]] = {
    ("andhrapradesh", "kadapa"): ("ysr", "ysrkadapa", "kadapa"),
    ("andhrapradesh", "ysr"): ("kadapa", "ysr", "ysrkadapa"),
    ("andhrapradesh", "ysrkadapa"): ("kadapa", "ysr", "ysrkadapa"),
    ("andhrapradesh", "ananthapuramu"): ("anantapur", "ananthapuramu"),
    ("andhrapradesh", "anantapur"): ("anantapur", "ananthapuramu"),
    ("andhrapradesh", "sripottisriramulunellore"): ("spsrnellore", "sripottisriramulunellore", "nellore"),
    ("andhrapradesh", "spsrnellore"): ("spsrnellore", "sripottisriramulunellore", "nellore"),
    ("haryana", "mewat"): ("nuh", "mewat"),
    ("haryana", "nuh"): ("nuh", "mewat"),
    ("haryana", "gurgaon"): ("gurugram", "gurgaon"),
    ("haryana", "gurugram"): ("gurugram", "gurgaon"),
    ("jammuandkashmir", "badgam"): ("budgam", "badgam"),
    ("jammuandkashmir", "budgam"): ("budgam", "badgam"),
    ("jammuandkashmir", "rajouri"): ("rajauri", "rajouri"),
    ("jammuandkashmir", "rajauri"): ("rajauri", "rajouri"),
    ("karnataka", "bagalkot"): ("bagalkote", "bagalkot"),
    ("karnataka", "bagalkote"): ("bagalkote", "bagalkot"),
    ("karnataka", "bangalorerural"): ("bengalururural", "bangalorerural"),
    ("karnataka", "bengalururural"): ("bengalururural", "bangalorerural"),
    ("karnataka", "bangaloreurban"): ("bengaluruurban", "bangaloreurban"),
    ("karnataka", "bengaluruurban"): ("bengaluruurban", "bangaloreurban"),
    ("karnataka", "bijapur"): ("vijayapura", "bijapur"),
    ("karnataka", "vijayapura"): ("vijayapura", "bijapur"),
    ("karnataka", "chamarajanagar"): ("chamarajanagara", "chamarajanagar"),
    ("karnataka", "chamarajanagara"): ("chamarajanagara", "chamarajanagar"),
    ("karnataka", "chikballapur"): ("chikkaballapura", "chikballapur"),
    ("karnataka", "chikkaballapura"): ("chikkaballapura", "chikballapur"),
    ("karnataka", "gulbarga"): ("kalaburagi", "gulbarga"),
    ("karnataka", "kalaburagi"): ("kalaburagi", "gulbarga"),
    ("karnataka", "mysore"): ("mysuru", "mysore"),
    ("karnataka", "mysuru"): ("mysuru", "mysore"),
    ("karnataka", "belgaum"): ("belagavi", "belgaum"),
    ("karnataka", "belagavi"): ("belagavi", "belgaum"),
    ("karnataka", "bellary"): ("ballari", "bellary"),
    ("karnataka", "ballari"): ("ballari", "bellary"),
    ("karnataka", "shimoga"): ("shivamogga", "shimoga"),
    ("karnataka", "shivamogga"): ("shivamogga", "shimoga"),
    ("karnataka", "tumkur"): ("tumakuru", "tumkur"),
    ("karnataka", "tumakuru"): ("tumakuru", "tumkur"),
    ("madhyapradesh", "khandwa"): ("eastnimar", "khandwa"),
    ("madhyapradesh", "eastnimar"): ("eastnimar", "khandwa"),
    ("madhyapradesh", "hoshangabad"): ("narmadapuram", "hoshangabad"),
    ("madhyapradesh", "narmadapuram"): ("narmadapuram", "hoshangabad"),
    ("maharashtra", "aurangabad"): ("chhatrapatisambhajinagar", "aurangabad"),
    ("maharashtra", "chhatrapatisambhajinagar"): ("chhatrapatisambhajinagar", "aurangabad"),
    ("maharashtra", "osmanabad"): ("dharashiv", "osmanabad"),
    ("maharashtra", "dharashiv"): ("dharashiv", "osmanabad"),
    ("maharashtra", "ahmednagar"): ("ahilyanagar", "ahmednagar"),
    ("maharashtra", "ahilyanagar"): ("ahilyanagar", "ahmednagar"),
    ("punjab", "firozepur"): ("ferozepur", "firozepur"),
    ("punjab", "ferozepur"): ("ferozepur", "firozepur"),
    ("punjab", "muktsar"): ("srimuktsarsahib", "muktsar"),
    ("punjab", "srimuktsarsahib"): ("srimuktsarsahib", "muktsar"),
    ("punjab", "nawanshahr"): ("shahidbhagatsinghnagar", "nawanshahr"),
    ("punjab", "shahidbhagatsinghnagar"): ("shahidbhagatsinghnagar", "nawanshahr"),
    ("sikkim", "eastdistrict"): ("gangtok", "eastdistrict"),
    ("sikkim", "gangtok"): ("gangtok", "eastdistrict"),
    ("sikkim", "northdistrict"): ("mangan", "northdistrict"),
    ("sikkim", "mangan"): ("mangan", "northdistrict"),
    ("sikkim", "southdistrict"): ("namchi", "southdistrict"),
    ("sikkim", "namchi"): ("namchi", "southdistrict"),
    ("sikkim", "westdistrict"): ("gyalshing", "westdistrict"),
    ("sikkim", "gyalshing"): ("gyalshing", "westdistrict"),
    ("telangana", "mahbubnagar"): ("mahabubnagar", "mahbubnagar"),
    ("telangana", "mahabubnagar"): ("mahabubnagar", "mahbubnagar"),
    ("telangana", "rangareddi"): ("rangareddy", "rangareddi"),
    ("telangana", "rangareddy"): ("rangareddy", "rangareddi"),
    ("uttarpradesh", "allahabad"): ("prayagraj", "allahabad"),
    ("uttarpradesh", "prayagraj"): ("prayagraj", "allahabad"),
    ("uttarpradesh", "faizabad"): ("ayodhya", "faizabad"),
    ("uttarpradesh", "ayodhya"): ("ayodhya", "faizabad"),
    ("uttarpradesh", "santravidasnagar"): ("bhadohi", "santravidasnagar"),
    ("uttarpradesh", "bhadohi"): ("bhadohi", "santravidasnagar"),
}

# Historical state transfer (Ladakh carved from Jammu & Kashmir in 2019).
LADAKH_DISTRICTS = {"kargil", "lehladakh", "leh"}

# Districts affected by splits where parent history must not be silently inherited.
BOUNDARY_REVIEW_DISTRICTS: set[tuple[str, str]] = {
    ("andhrapradesh", "kakinada"),
    ("andhrapradesh", "drbrambedkarkonaseema"),
    ("andhrapradesh", "allurisitharamaraju"),
    ("westbengal", "purbabardhaman"),
    ("westbengal", "paschimbardhaman"),
    ("westbengal", "bardhaman"),
}

SEASON_ALIASES: dict[str, str] = {
    "kharif": "kharif",
    "rabi": "rabi",
    "zaid": "summer",
    "summer": "summer",
    "autumn": "autumn",
    "winter": "winter",
    "wholeyear": "wholeyear",
}

SEASON_DISPLAY: dict[str, str] = {
    "kharif": "Kharif",
    "rabi": "Rabi",
    "summer": "Zaid",
    "autumn": "Autumn",
    "winter": "Winter",
    "wholeyear": "Whole Year",
}


def norm_key(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def norm_state(value: object) -> str:
    raw = norm_key(value)
    return STATE_ALIASES.get(raw, raw)


def norm_season(value: object) -> str:
    return SEASON_ALIASES.get(norm_key(value), norm_key(value))


def india_season_for_date(day: date | None = None) -> str:
    day = day or date.today()
    if 6 <= day.month <= 9:
        return "Kharif"
    if day.month in (10, 11, 12, 1):
        return "Rabi"
    return "Zaid"


def resolve_district_scope(state_name: str, district_name: str) -> dict:
    """Resolve normalized state and candidate district keys without unsafe cross-split borrowing."""
    sk = norm_state(state_name)
    dk = norm_key(district_name)
    state_candidates = [sk]
    # Historical records prior to 2019 placed Kargil and Leh under Jammu & Kashmir.
    if sk == "ladakh" or (sk == "jammuandkashmir" and dk in LADAKH_DISTRICTS):
        state_candidates = ["ladakh", "jammuandkashmir"]

    if (sk, dk) in BOUNDARY_REVIEW_DISTRICTS:
        return {
            "state_key": sk,
            "state_candidates": tuple(state_candidates),
            "district_key": dk,
            "district_candidates": (dk,),
            "match_status": "boundary_review",
            "alias_used": False,
        }

    synonyms = DISTRICT_SYNONYMS.get((sk, dk), (dk,))
    alias_used = len(synonyms) > 1 and synonyms[0] != dk
    return {
        "state_key": sk,
        "state_candidates": tuple(dict.fromkeys(state_candidates)),
        "district_key": dk,
        "district_candidates": tuple(dict.fromkeys([dk, *synonyms])),
        "match_status": "alias_matched" if len(synonyms) > 1 else "exact_name",
        "alias_used": alias_used,
    }


def clean_production_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw crop production dataframe cleanly without fabricating zeroes."""
    frame = df.drop_duplicates().copy()
    frame = frame.dropna(subset=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"])
    frame["Crop_Year"] = pd.to_numeric(frame["Crop_Year"], errors="coerce")
    frame["Area"] = pd.to_numeric(frame["Area"], errors="coerce")
    frame["Production"] = pd.to_numeric(frame["Production"], errors="coerce")
    frame = frame[frame["Crop_Year"].between(1900, 2100) & (frame["Area"] > 0)].copy()

    frame["state_key"] = frame["State_Name"].map(norm_state)
    frame["district_key"] = frame["District_Name"].map(norm_key)
    frame["season_key"] = frame["Season"].map(norm_season)
    frame["crop_key_raw"] = frame["Crop"].map(norm_key)

    valid_prod = frame["Production"].notna() & (frame["Production"] > 0)
    frame["yield_ratio"] = np.where(valid_prod, frame["Production"] / frame["Area"], np.nan)
    frame["has_positive_production"] = valid_prod
    return frame
