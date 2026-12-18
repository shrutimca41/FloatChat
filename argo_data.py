"""Gets ARGO data: live from the Argo archive (via argopy/ERDDAP) or a built-in sample."""
import os
import hashlib
import pickle
import datetime as dt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
SAMPLE_ONLY = os.environ.get("FLOATCHAT_SAMPLE_ONLY") == "1"


# ---------- live data ----------
def _fetch_real(box, d0, d1, depth, wmo):
    from argopy import DataFetcher  # pip install argopy
    f = DataFetcher(src="erddap", mode="standard")
    if wmo:
        f = f.float(int(wmo))
    else:
        lon0, lon1, lat0, lat1 = box
        f = f.region([lon0, lon1, lat0, lat1, depth[0], depth[1], d0, d1])
    ds = f.to_xarray()
    return ds.to_dataframe().reset_index()


def _normalise(df):
    names = {"PLATFORM_NUMBER": "float", "CYCLE_NUMBER": "cycle", "TIME": "time",
             "LATITUDE": "lat", "LONGITUDE": "lon", "PRES": "depth", "TEMP": "temp",
             "PSAL": "psal", "TEMP_QC": "temp_qc", "PSAL_QC": "psal_qc"}
    df = df[[c for c in names if c in df.columns]].rename(columns=names).copy()
    df["float"] = pd.to_numeric(df["float"], errors="coerce").astype("Int64").astype(str)
    df["time"] = pd.to_datetime(df["time"])
    for c in ("temp_qc", "psal_qc"):
        if c not in df:
            df[c] = "1"
        df[c] = df[c].astype(str).str.replace("b'", "").str.replace("'", "").str.strip()
    return df


# ---------- built-in sample (6 floats, 3 cycles each) ----------
SAMPLE_FLOATS = [
    # id, lat, lon, first date, surface T, surface S
    ("2902750", 12.6, 57.0, "2024-07-02", 27.8, 35.6),
    ("2902746", 19.2, 66.5, "2024-05-20", 30.1, 36.2),
    ("2902745", 15.4, 63.8, "2024-03-12", 28.6, 35.9),
    ("2902748", 8.1, 73.5, "2024-01-25", 28.9, 34.9),
    ("2902747", 13.5, 87.2, "2023-11-08", 29.2, 34.1),
    ("2902749", 11.2, 94.5, "2023-08-15", 29.5, 33.5),
]


def _sample():
    rows = []
    z = np.arange(0, 1001, 10.0)
    for i, (fid, lat, lon, d, t0, s0) in enumerate(SAMPLE_FLOATS):
        rng = np.random.default_rng(int(fid))
        for cyc in range(3):
            date = pd.Timestamp(d) + pd.Timedelta(days=10 * cyc)
            temp = 4 + (t0 - 4) * np.exp(-z / 180) + rng.normal(0, 0.05, z.size)
            sal = s0 - 0.25 * np.exp(-z / 60) + 0.9 * (1 - np.exp(-z / 300)) * (1 if s0 < 35 else 0.2) + rng.normal(0, 0.01, z.size)
            for k, zz in enumerate(z):
                tq, sq, t_, s_ = "1", "1", temp[k], sal[k]
                if cyc == 1 and k == 40:
                    tq = "3"            # demo: a flagged-bad reading
                if cyc == 1 and k == 55:
                    s_, sq = np.nan, "9"  # demo: a missing reading
                rows.append((fid, cyc + 1, date, lat + 0.05 * cyc, lon + 0.05 * cyc, zz, t_, s_, tq, sq))
    return pd.DataFrame(rows, columns=["float", "cycle", "time", "lat", "lon", "depth", "temp", "psal", "temp_qc", "psal_qc"])


def _filter_sample(box, d0, d1, wmo):
    df = _sample()
    if wmo:
        return df[df["float"] == str(wmo)]
    lon0, lon1, lat0, lat1 = box
    return df[df.lon.between(lon0, lon1) & df.lat.between(lat0, lat1) &
              df.time.between(pd.Timestamp(d0), pd.Timestamp(d1))]


# ---------- public ----------
def get_data(box, dates, depth, wmo=None):
    """Returns (dataframe, source_label, warning_or_None)."""
    d0, d1 = dates
    key = hashlib.md5(repr((box, dates, depth, wmo)).encode()).hexdigest()
    path = os.path.join(CACHE, key + ".pkl")
    warning = None
    if not SAMPLE_ONLY:
        if os.path.exists(path):
            with open(path, "rb") as fh:
                return pickle.load(fh), "ARGO archive (cached)", None
        try:
            df = _normalise(_fetch_real(box, d0, d1, depth, wmo))
            with open(path, "wb") as fh:
                pickle.dump(df, fh)
            return df, "ARGO archive (live, via ERDDAP)", None
        except Exception as e:  # no internet, argopy missing, server busy, empty result...
            warning = f"Could not read the live ARGO archive ({type(e).__name__}: {str(e)[:120]}). Showing the built-in sample instead."
    df = _filter_sample(box, d0, d1, wmo)
    if df.empty:  # sample only holds 2023-2024, so ignore the date window rather than show nothing
        df = _filter_sample(box, "1990-01-01", "2100-01-01", wmo)
        if not df.empty:
            warning = (warning + " " if warning else "") + "The sample only has profiles from 2023-2024, so I ignored your date range."
    return df, "built-in sample (not the full archive)", warning


def _qc(x):
    try:
        return str(int(float(x)))
    except Exception:
        return "9"


def _stats(z, v, q):
    """Summary of the good (flag 1 or 2) values of one parameter."""
    ok = [(zz, vv) for zz, vv, qq in zip(z, v, q) if vv is not None and qq in ("1", "2")]
    if len(ok) < 2:
        return None
    zz = np.array([o[0] for o in ok]); vv = np.array([o[1] for o in ok])
    grad = np.where(zz < 30, 0, np.gradient(vv, zz))
    return {"surface": round(float(vv[0]), 3), "min": round(float(vv.min()), 3), "min_depth": round(float(zz[vv.argmin()]), 1),
            "max": round(float(vv.max()), 3), "max_depth": round(float(zz[vv.argmax()]), 1),
            "steepest_depth": round(float(zz[np.abs(grad).argmax()]), 1)}


def build(df, depth, max_profiles=40):
    """One entry per float cycle, holding BOTH temperature and salinity with their quality flags."""
    from nlp import region_of
    df = df[df["depth"].between(depth[0], depth[1])]
    profiles = []
    for (fl, cy), g in df.groupby(["float", "cycle"]):
        g = g.sort_values("depth")
        if len(g) < 2 or g[["temp", "psal"]].notna().sum().sum() == 0:
            continue
        z = [round(float(x), 1) for x in g["depth"]]
        t = [None if pd.isna(x) else round(float(x), 3) for x in g["temp"]]
        s = [None if pd.isna(x) else round(float(x), 3) for x in g["psal"]]
        tq = [_qc(x) if tv is not None else "9" for x, tv in zip(g["temp_qc"], t)]
        sq = [_qc(x) if sv is not None else "9" for x, sv in zip(g["psal_qc"], s)]
        lat, lon = round(float(g["lat"].iloc[0]), 3), round(float(g["lon"].iloc[0]), 3)
        profiles.append({
            "float": fl, "cycle": int(cy), "date": g["time"].iloc[0].strftime("%Y-%m-%d"), "lat": lat, "lon": lon,
            "area": region_of(lat, lon), "depth": z, "temp": t, "temp_qc": tq, "psal": s, "psal_qc": sq, "levels": len(z),
            "stats": {"TEMP": _stats(z, t, tq), "PSAL": _stats(z, s, sq)},
        })
    profiles.sort(key=lambda p: p["date"], reverse=True)
    return len(profiles), profiles[:max_profiles]


# ---------- user-uploaded dataset ----------
UPLOAD_PATH = os.path.join(CACHE, "upload.pkl")
UPLOADED, UPLOAD_INFO = None, None
ALIASES = {
    "float": ["platform_number", "float", "float_id", "wmo", "platform", "argo_id", "platform_id"],
    "cycle": ["cycle_number", "cycle", "profile", "profile_number", "n_prof"],
    "time": ["time", "juld", "date", "datetime", "timestamp"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "long"],
    "depth": ["pres", "pres_adjusted", "pressure", "depth", "depth_m", "z"],
    "temp": ["temp", "temp_adjusted", "temperature", "temperature_c", "temp_c"],
    "psal": ["psal", "psal_adjusted", "salinity", "salinity_psu", "sal", "psu"],
    "temp_qc": ["temp_qc", "temperature_qc", "temp_adjusted_qc", "temp_c_qc"],
    "psal_qc": ["psal_qc", "salinity_qc", "psal_adjusted_qc", "sal_qc"],
}


def _map_columns(df):
    lower = {str(c).strip().lower(): c for c in df.columns}
    found = {}
    for std, names in ALIASES.items():
        for nm in names:
            if nm in lower:
                found[std] = lower[nm]
                break
    missing = [k for k in ("time", "lat", "lon", "depth") if k not in found]
    if missing or not ("temp" in found or "psal" in found):
        raise ValueError("I could not find these columns: " + ", ".join(missing + ([] if ("temp" in found or "psal" in found) else ["temperature or salinity"])) +
                         ". Expected names like time, latitude, longitude, pres (or depth), temp, psal.")
    out = pd.DataFrame({k: df[v] for k, v in found.items()})
    for k in ("temp", "psal"):
        out[k] = pd.to_numeric(out[k], errors="coerce") if k in out else np.nan
    for k in ("lat", "lon", "depth"):
        out[k] = pd.to_numeric(out[k], errors="coerce")
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out = out.dropna(subset=["time", "lat", "lon", "depth"])
    if "float" in out:
        out["float"] = out["float"].astype(str).str.extract(r"(\d+)")[0].fillna("upload")
    else:
        out["float"] = "upload"
    if "cycle" in out:
        out["cycle"] = pd.to_numeric(out["cycle"], errors="coerce").fillna(0).astype(int)
    else:  # one profile per float + date + position
        out["cycle"] = out.groupby(["float", "time", "lat", "lon"], sort=False).ngroup() + 1
    for c in ("temp_qc", "psal_qc"):
        out[c] = out[c].astype(str).str.extract(r"(\d)")[0].fillna("1") if c in out else "1"
    return out[["float", "cycle", "time", "lat", "lon", "depth", "temp", "psal", "temp_qc", "psal_qc"]].reset_index(drop=True), found


def read_upload(path, filename):
    """Reads a .csv/.txt or Argo .nc file, stores it, and returns a short description."""
    global UPLOADED, UPLOAD_INFO
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext in ("csv", "txt", "tsv"):
        raw = pd.read_csv(path, sep=None, engine="python")
    elif ext in ("nc", "nc4", "cdf"):
        import xarray as xr  # pip install xarray netCDF4
        raw = xr.open_dataset(path).to_dataframe().reset_index()
    else:
        raise ValueError("Please upload a .csv or .nc file.")
    df, found = _map_columns(raw)
    if df.empty:
        raise ValueError("The file has no usable rows (check the time, latitude, longitude and depth columns).")
    UPLOADED = df
    UPLOAD_INFO = {
        "filename": filename, "rows": int(len(df)), "floats": int(df["float"].nunique()),
        "profiles": int(df.groupby(["float", "cycle"]).ngroup().nunique()),
        "from": df["time"].min().strftime("%Y-%m-%d"), "to": df["time"].max().strftime("%Y-%m-%d"),
        "parameters": [n for n, k in (("temperature", "temp"), ("salinity", "psal")) if df[k].notna().any()],
        "lat": [round(float(df.lat.min()), 2), round(float(df.lat.max()), 2)],
        "lon": [round(float(df.lon.min()), 2), round(float(df.lon.max()), 2)],
    }
    with open(UPLOAD_PATH, "wb") as fh:
        pickle.dump((df, UPLOAD_INFO), fh)
    return UPLOAD_INFO


def clear_upload():
    global UPLOADED, UPLOAD_INFO
    UPLOADED, UPLOAD_INFO = None, None
    if os.path.exists(UPLOAD_PATH):
        os.remove(UPLOAD_PATH)


def get_uploaded(box, dates, wmo):
    df = UPLOADED
    if wmo:
        return df[df["float"] == str(wmo)]
    if box is not None:
        lon0, lon1, lat0, lat1 = box
        df = df[df.lon.between(lon0, lon1) & df.lat.between(lat0, lat1)]
    if dates is not None:
        df = df[df.time.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]) + pd.Timedelta(days=1))]
    return df


def sample_csv():
    return _sample().to_csv(index=False)


if os.path.exists(UPLOAD_PATH):
    try:
        with open(UPLOAD_PATH, "rb") as _fh:
            UPLOADED, UPLOAD_INFO = pickle.load(_fh)
    except Exception:
        UPLOADED, UPLOAD_INFO = None, None
