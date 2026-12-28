"""
Health, economy and quality of life across countries, analyzed with MCA.

Health data   : WHO Global Health Observatory (GHO) OData API, with the World Bank
                API as a fallback (WHO lists the GHO API as deprecated).
Economic data : World Bank API.

Install : pip install -U pandas numpy requests prince matplotlib
Run     : python who_health_mca.py
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import prince
import requests

GHO = "https://ghoapi.azureedge.net/api"
WB = "https://api.worldbank.org/v2"
START, END = 2015, 2026

# name: (WHO GHO code, World Bank code, factor applied to World Bank values)
INDICATORS = {
    # health system and spending
    "health_exp_pc":  ("GHED_CHE_pc_US_SHA2011", "SH.XPD.CHEX.PC.CD", 1),
    "health_exp_gdp": ("GHED_CHEGDP_SHA2011",    "SH.XPD.CHEX.GD.ZS", 1),
    "out_of_pocket":  ("GHED_OOPSCHE_SHA2011",   "SH.XPD.OOPC.CH.ZS", 1),
    "uhc_index":      ("UHC_INDEX_REPORTED",     "SH.UHC.SRVS.CV.XD", 1),
    "doctors":        ("HWF_0001",               "SH.MED.PHYS.ZS", 10),  # per 10,000
    # quality of life
    "life_expect":    ("WHOSIS_000001",          "SP.DYN.LE00.IN", 1),
    "under5_mort":    ("MDG_0000000007",         "SH.DYN.MORT", 1),
    "maternal_mort":  ("MDG_0000000026",         "SH.STA.MMRT", 1),
    "basic_water":    ("WSH_WATER_BASIC",        "SH.H2O.BASW.ZS", 1),
    "pm25":           ("SDGPM25",                "EN.ATM.PM25.MC.M3", 1),
    # economy (World Bank only)
    "gdp_pc_ppp":     (None,                     "NY.GDP.PCAP.PP.CD", 1),
    "unemployment":   (None,                     "SL.UEM.TOTL.ZS", 1),
}


def get_json(url, params=None, retries=3):
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_countries():
    """Countries with region and income group (aggregates such as 'World' removed)."""
    rows = get_json(f"{WB}/country", {"format": "json", "per_page": 400})[1]
    return pd.DataFrame(
        [{"iso3": r["id"], "country": r["name"],
          "region": r["region"]["value"].strip(), "income": r["incomeLevel"]["value"]}
         for r in rows if r["region"]["id"] != "NA"]
    ).set_index("iso3")


def latest(df):
    """Most recent value per country."""
    df = df.dropna()
    df = df[df["year"].between(START, END)]
    return df.sort_values("year").groupby("iso3")["value"].last()


def fetch_who(code):
    url, params = f"{GHO}/{code}", {"$filter": f"TimeDim ge {START}"}
    rows = []
    while url:
        page = get_json(url, params)
        rows += page["value"]
        url, params = page.get("@odata.nextLink"), None
    # keep country totals only (both sexes, urban and rural together)
    totals = (None, "SEX_BTSX", "RESIDENCEAREATYPE_TOTL")
    return latest(pd.DataFrame(
        [{"iso3": r["SpatialDim"], "year": int(r["TimeDim"]), "value": r["NumericValue"]}
         for r in rows
         if r.get("SpatialDimType") == "COUNTRY" and r.get("Dim1") in totals],
        columns=["iso3", "year", "value"],
    ))


def fetch_worldbank(code):
    params = {"format": "json", "per_page": 20000, "date": f"{START}:{END}"}
    meta, rows = get_json(f"{WB}/country/all/indicator/{code}", params)
    for page in range(2, meta["pages"] + 1):
        rows += get_json(f"{WB}/country/all/indicator/{code}", {**params, "page": page})[1]
    return latest(pd.DataFrame(
        [{"iso3": r["countryiso3code"], "year": int(r["date"]), "value": r["value"]}
         for r in rows],
        columns=["iso3", "year", "value"],
    ))


def build_dataset():
    data = fetch_countries()
    sources, who_alive = {}, True
    for name, (who_code, wb_code, factor) in INDICATORS.items():
        series = pd.Series(dtype=float)
        if who_code and who_alive:
            try:
                series, sources[name] = fetch_who(who_code), f"WHO GHO {who_code}"
            except requests.ConnectionError:
                who_alive = False  # don't keep retrying an unreachable server
                print("WHO API unreachable, using the World Bank instead.")
            except Exception as error:
                print(f"WHO failed for {name}: {error}")
        if series.empty:
            try:
                series = fetch_worldbank(wb_code) * factor
                sources[name] = f"World Bank {wb_code}"
            except Exception as error:
                print(f"Skipping {name}: {error}")
                continue
        data[name] = series
        print(f"{name:15s} {data[name].notna().sum():3d} countries  <- {sources[name]}")
    pd.Series(sources, name="source").to_csv("sources.csv")
    return data


def categorize(data, min_share=0.7):
    """Impute the gaps, then cut every indicator into three equal-sized classes."""
    names = [n for n in INDICATORS if n in data and data[n].notna().any()]
    data = data[data[names].notna().mean(axis=1) >= min_share].copy()
    imputed = data[names].fillna(data.groupby("income")[names].transform("median"))
    imputed = imputed.fillna(imputed.median())
    print(f"\n{len(data)} countries kept, {data[names].isna().mean().mean():.1%} values imputed")

    cats = pd.DataFrame(index=data.index)
    for name in names:
        cats[name] = pd.qcut(imputed[name].rank(method="first"), 3,
                             labels=["low", "mid", "high"]).astype(str)
    return data, cats


def run_mca(data, cats):
    Q, J = cats.shape[1], cats.nunique().sum()
    mca = prince.MCA(n_components=J - Q, correction="greenacre",
                     engine="scipy").fit(cats)
    pct = mca.percentage_of_variance_
    print("\nGreenacre % of inertia:", np.round(pct[:4], 1))

    G = mca.column_coordinates(cats)[[0, 1]]
    F = mca.row_coordinates(cats)[[0, 1]]
    print("\nCategory coordinates:\n", G.round(2))

    # Supplementary variables: they do not build the axes, they are only projected.
    # Barycenter of the countries in each group divided by sqrt(raw eigenvalue).
    raw = prince.MCA(n_components=2, engine="scipy").fit(cats).eigenvalues_
    sup = pd.concat([F.groupby(data[v]).mean() for v in ["income", "region"]])
    sup = sup / np.sqrt(raw)

    plt.figure(figsize=(14, 10))
    plt.scatter(F[0], F[1], s=10, color="lightgrey", label="Countries")
    for iso3, row in F.iterrows():
        plt.annotate(iso3, (row[0], row[1]), fontsize=6, color="grey")
    for points, color, label in [(G, "red", "Active categories"),
                                 (sup, "blue", "Income / region (supplementary)")]:
        plt.scatter(points[0], points[1], marker="^", color=color, label=label)
        for name, row in points.iterrows():
            plt.annotate(str(name).replace("__", ": "), (row[0], row[1]),
                         fontsize=8, color=color)
    plt.axhline(0, color="grey", lw=0.5)
    plt.axvline(0, color="grey", lw=0.5)
    plt.xlabel(f"Dim 1 ({pct[0]:.1f}%)")
    plt.ylabel(f"Dim 2 ({pct[1]:.1f}%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mca_map.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    raw_data = build_dataset()
    raw_data.to_csv("health_raw.csv")
    data, categories = categorize(raw_data)
    categories.join(data[["country", "region", "income"]]).to_csv("health_mca.csv")
    run_mca(data, categories)
