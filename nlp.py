"""Turns a plain-English sentence into a structured ARGO query (no API key needed)."""
import re
import datetime as dt

# name -> [lon_min, lon_max, lat_min, lat_max]
REGIONS = {
    "laccadive sea": [70, 78, 6, 14],
    "andaman sea": [92, 100, 6, 16],
    "bay of bengal": [78, 100, 5, 23],
    "arabian sea": [50, 78, 5, 25],
    "gulf of aden": [43, 52, 11, 15],
    "red sea": [32, 43, 13, 28],
    "equatorial indian ocean": [50, 100, -5, 5],
    "southern indian ocean": [20, 120, -60, -30],
    "indian ocean": [20, 120, -40, 30],
    "north atlantic": [-80, 0, 10, 60],
    "south atlantic": [-60, 20, -50, 0],
    "mediterranean sea": [-6, 36, 30, 46],
    "western north pacific": [120, 180, 10, 50],
}
ALIASES = {
    "bengal": "bay of bengal", "bob": "bay of bengal",
    "arabian": "arabian sea", "laccadive": "laccadive sea",
    "andaman": "andaman sea", "mediterranean": "mediterranean sea",
}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}

FAQ = {
    "argo": "Argo is a global fleet of about 4,000 robotic floats. Each float drifts at depth, dives to 2000 m every ~10 days, and measures temperature and salinity on the way up, then sends the data by satellite.",
    "thermocline": "The thermocline is the layer where the water temperature drops fastest with depth. Warm sunlit water sits on top, cold deep water below, and the thermocline is the steep step in between.",
    "salinity": "Salinity is how salty the water is. Argo reports it in PSU (practical salinity units). Open-ocean water is usually 34 to 36 PSU; rivers and heavy rain make it lower.",
    "psu": "PSU means practical salinity unit. 35 PSU is roughly 35 grams of salt per kilogram of seawater.",
    "quality flag": "Every Argo value has a quality flag: 1 = good, 2 = probably good, 3 = probably bad, 4 = bad, 9 = missing. FloatChat only plots values flagged 1 or 2.",
    "qc": "Every Argo value has a quality flag: 1 = good, 2 = probably good, 3 = probably bad, 4 = bad, 9 = missing. FloatChat only plots values flagged 1 or 2.",
    "pressure": "Argo floats measure pressure in decibars (dbar). 1 dbar is almost exactly 1 metre of water depth, so FloatChat shows pressure as depth in metres.",
    "profile": "A profile is one trip of a float from deep to surface: a list of measurements (temperature, salinity) at many depths, at one place and one date.",
    "float": "An Argo float is a robot about 1.2 m long. It sinks, drifts with the current, then rises while measuring the water, and repeats this every ~10 days for years.",
}

ACTION = re.compile(r"\b(show|plot|compare|find|get|give|display|list|draw|profile|profiles|between|in the|surface)\b", re.I)


def _find_regions(text):
    t = " " + text.lower() + " "
    found = []
    for name in sorted(REGIONS, key=len, reverse=True):
        if name in t:
            found.append(name)
            t = t.replace(name, " ")
    for alias, name in ALIASES.items():
        if re.search(r"\b" + alias + r"\b", t) and name not in found:
            found.append(name)
            t = re.sub(r"\b" + alias + r"\b", " ", t)
    return found


def parse(question):
    q = question.strip()
    low = q.lower()
    out = {"question": q, "notes": []}

    regions = _find_regions(low)
    float_m = re.search(r"float\s*(?:no\.?|number|id)?\s*#?(\d{6,8})", low)

    # FAQ / explanation questions
    if not regions and not float_m and not ACTION.search(low):
        for key, ans in FAQ.items():
            if key in low:
                return {"kind": "faq", "question": q, "answer": ans}
    out["kind"] = "data"

    # parameter
    if re.search(r"salin|salt|psu", low):
        out["param"] = "PSAL"
    else:
        out["param"] = "TEMP"
    out["param_label"] = "salinity" if out["param"] == "PSAL" else "temperature"

    # region(s)
    out["region_given"] = bool(regions)
    out["float_id"] = float_m.group(1) if float_m else None
    if out["float_id"]:
        regions = []
    if not regions and not out["float_id"]:
        regions = ["indian ocean"]
        out["notes"].append("No region found, so I used the whole Indian Ocean.")
    out["regions"] = [{"name": r, "box": REGIONS[r]} for r in regions[:2]]
    out["compare"] = len(out["regions"]) == 2

    # depth window
    d0, d1, dlabel = 0, 1000, "0-1000 m"
    m = re.search(r"between\s+(\d+)\s*(?:m|metres|meters)?\s*(?:and|to|-)\s*(\d+)\s*(?:m|metres|meters)?", low)
    if m:
        d0, d1 = sorted((int(m.group(1)), int(m.group(2))))
    elif re.search(r"\bsurface\b", low):
        d0, d1 = 0, 10
    else:
        m = re.search(r"(?:top|upper|first|above|shallower than|upto|up to)\s+(\d+)\s*(?:m\b|metres|meters)", low)
        m2 = re.search(r"(?:below|deeper than|beyond)\s+(\d+)\s*(?:m\b|metres|meters)", low)
        if m:
            d1 = int(m.group(1))
        elif m2:
            d0 = int(m2.group(1))
    out["depth"] = [d0, d1]
    out["depth_label"] = "surface layer (0-10 m)" if (d0, d1) == (0, 10) else f"{d0}-{d1} m"

    # dates
    today = dt.date.today()
    ym = re.search(r"\b(19[89]\d|20[0-4]\d)\b", low)
    out["date_given"] = bool(ym)
    month = next((n for m_, n in MONTHS.items() if re.search(r"\b" + m_ + r"\b", low)), None)
    if ym:
        y = int(ym.group(1))
        if month:
            start = dt.date(y, month, 1)
            end = (dt.date(y + (month == 12), (month % 12) + 1, 1) - dt.timedelta(days=1))
            out["date_label"] = start.strftime("%B %Y")
        else:
            start, end = dt.date(y, 1, 1), dt.date(y, 12, 31)
            out["date_label"] = str(y)
    elif out["float_id"]:
        start, end = dt.date(2000, 1, 1), today
        out["date_label"] = "all dates"
    else:
        start, end = today - dt.timedelta(days=60), today
        out["date_label"] = "last 60 days"
        out["notes"].append("No date found, so I used the last 60 days. Add a year, e.g. 'in 2023'.")
    out["dates"] = [start.isoformat(), end.isoformat()]
    return out


def region_of(lat, lon):
    """Name of the smallest known region containing a point (for the results table)."""
    best, area = "Open ocean", 1e9
    for name, (x0, x1, y0, y1) in REGIONS.items():
        if x0 <= lon <= x1 and y0 <= lat <= y1 and (x1 - x0) * (y1 - y0) < area:
            best, area = name.title(), (x1 - x0) * (y1 - y0)
    return best
