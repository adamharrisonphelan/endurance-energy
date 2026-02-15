"""
LCOE Analysis v3 — Multi-Size, Substation-Routed + Coastal Heatmap
===================================================================
Changes from v2 (lcoe_analysis_corrected.py):
  1. Cables routed to nearest major coastal substation (>=69kV, <=50km from
     coast) using EIA-860 power plant data.
  2. Coastal LCOE heatmap: US coastline sampled every 25 km (Natural Earth
     10m), minimum achievable LCOE computed from all real vents.
  3. Architecture supports world-map extension (US grid data first,
     country-level fallback elsewhere).
  4. Multi-size plant model: 2MW, 10MW, 50MW, 250MW, 1GW — automatically
     selects the largest plant size that fits within the local grid's
     baseload demand.  Small island grids get appropriately sized plants.
     Replicates all 5 columns of LCOE_Model_v2.xlsm.

Carried forward from v2:
  - Only confirmed hydrothermal vents >= 200 C
  - BA_TO_HUB mapping for EIA ICE wholesale hubs
  - EIA Form 861 demand by BA with baseload adjustment
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
import pyproj
from shapely.geometry import Point, box
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import warnings, sys, json, time, math
from urllib.request import Request, urlopen
from urllib.parse import urlencode

warnings.filterwarnings("ignore")

###############################################################################
# SECTION 0 — CONFIGURATION
###############################################################################
BASE_DIR   = Path("/Users/adamphelan/Downloads/LCOE/endurance-energy-main")
ECON_DIR   = BASE_DIR / "economic-analysis"
DATA_DIR   = ECON_DIR / "data"
OUTPUT_DIR = ECON_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

KM_TO_MILES    = 0.621371
BASELOAD_FACTOR = 0.67          # 67% of total load = baseload demand

# Substation filtering
SUBSTATION_MIN_KV  = 69         # Minimum voltage for qualifying substations
COAST_BUFFER_KM    = 50         # Max distance from coastline for "coastal" sub

# Coastal heatmap
COASTAL_SAMPLE_KM  = 25         # Sample interval along coastline
MAX_CABLE_DISTANCE_KM = 1500   # Max cable distance for candidate countries
US_BBOX            = (-180, 17, -60, 72)  # Generous US bbox (incl. HI, AK)

# EIA-860 power plant data (includes lat/lon, grid voltage, BA code for all US plants)
EIA860_ZIP = "eia860_2024.zip"
EIA860_PLANT_SHEET = "2___Plant_Y2024.xlsx"

###############################################################################
# SECTION 0b — MULTI-SIZE LCOE MODEL  (replicates all 5 columns of Excel)
###############################################################################

# Plant size definitions — values from LCOE_Model_v2.xlsm
# capex_base: [sCO2 Loop, Subsea Vehicle, Electrical BOP, Well Drilling,
#              Wellhead, Decommission]  in USD
PLANT_SIZES = {
    "2MW": {
        "net_mw": 2,       "strike_price": 210.0,
        "capex_base": [3_600_000, 1_800_000, 540_000,
                       1_250_000, 250_000, 500_000],
        "cable_type": "AC", "voltage_kv": 12,  "n_conductors": 3,
    },
    "10MW": {
        "net_mw": 10,      "strike_price": 125.0,
        "capex_base": [11_250_000, 5_625_000, 1_687_500,
                       2_500_000, 500_000, 500_000],
        "cable_type": "AC", "voltage_kv": 36,  "n_conductors": 3,
    },
    "50MW": {
        "net_mw": 50,      "strike_price": 125.0,
        "capex_base": [49_500_000, 24_750_000, 7_425_000,
                       5_000_000, 1_000_000, 1_423_125],
        "cable_type": "AC", "voltage_kv": 66,  "n_conductors": 3,
    },
    "250MW": {
        "net_mw": 250,     "strike_price": 125.0,
        "capex_base": [193_789_200, 96_894_600, 29_068_400,
                       19_574_700, 3_914_900, 5_571_400],
        "cable_type": "HVDC", "voltage_kv": 220, "n_conductors": 2,
    },
    "1GW": {
        "net_mw": 1000,    "strike_price": 100.0,
        "capex_base": [627_877_000, 313_938_500, 94_181_600,
                       63_422_000, 12_684_300, 18_051_300],
        "cable_type": "HVDC", "voltage_kv": 400, "n_conductors": 2,
    },
}

# Common constants (same across all sizes)
_CF        = 0.9           # Capacity factor
_LIFE      = 30            # Plant life (years)
_DR        = 0.08          # Real WACC
_CRF       = (_DR * (1 + _DR)**_LIFE) / ((1 + _DR)**_LIFE - 1)
_SUB_EFF   = 0.95          # Substation efficiency
_FOM_KW_YR = 60.0          # Fixed O&M $/kW-yr
_VOM_MWH   = 3.0           # Variable O&M $/MWh
_ROYALTY_R  = 0.0175        # Royalty as fraction of strike price
_PTAX      = 0.01          # Property tax rate
_INS       = 0.006         # Insurance rate
_DAY_RATE  = 180_000       # Cable installation day rate $/day


def _compute_cable_and_losses(gross_mw, distance_km, p):
    """Compute cable losses, cable CAPEX, and net MW for a given Gross MW.
    Returns (total_loss_kw, cable_capex, net_mw).
    p is a PLANT_SIZES entry dict.
    """
    V_kV = p["voltage_kv"]
    is_ac = (p["cable_type"] == "AC")
    n_cond = p["n_conductors"]

    # Current calculation
    if is_ac:
        current = (gross_mw * 1e6) / (math.sqrt(3) * V_kV * 1e3 * 0.95)
        mva     = gross_mw / (math.sqrt(3) * 0.95)
    else:
        current = (gross_mw * 1e6) / (V_kV * 1e3 * 0.95)
        mva     = gross_mw / 0.95  # used only for AC substation components

    # Cable physical properties
    csa = current * 0.3551 + 0.0001          # cross-section area mm²
    R   = 1.724e-8 * distance_km * 1000 / (csa / 1e6)  # resistance Ω
    cable_loss_kw = current**2 * R / 1000

    # Cable material cost (CSA × $/m × conductors × length)
    cable_mat = csa * 0.3476 * n_cond * distance_km * 1000

    # Installation cost
    inst_hrs  = (1/0.3 + 1/1 + 1/0.5) * distance_km + 48
    inst_cost = (_DAY_RATE / 24) * inst_hrs

    # Offshore substation
    off_foundation = gross_mw * 1000 * 303.09
    if is_ac:
        # AC: breaker + switchgear + transformer + shunt reactor + series cap + SVC
        off_sub = (off_foundation
                   + V_kV * 818.42        # circuit breaker
                   + V_kV * 14_018        # switchgear
                   + mva * 11_879         # transformer
                   + mva * 35_226         # shunt reactor
                   + mva * 22_047         # series capacitor
                   + mva * 105_060)       # static VAR compensator
    else:
        # HVDC: foundation + converter
        off_sub = off_foundation + gross_mw * 142.61 * 1000

    # Onshore substation (same equipment, different foundation formula)
    on_foundation = V_kV * 6533.1
    if is_ac:
        on_sub = (on_foundation
                  + V_kV * 818.42
                  + V_kV * 14_018
                  + mva * 11_879
                  + mva * 35_226
                  + mva * 22_047
                  + mva * 105_060)
    else:
        on_sub = on_foundation + gross_mw * 142.61 * 1000

    # Total losses and net power
    total_loss_kw = cable_loss_kw + (1 - _SUB_EFF) * gross_mw * 1000
    net_mw = gross_mw - total_loss_kw / 1000

    # Cable CAPEX (scaled by gross/net to account for oversizing)
    cable_capex = (cable_mat + inst_cost + off_sub + on_sub) / net_mw * gross_mw

    return total_loss_kw, cable_capex, net_mw


def _solve_gross_mw(net_target_mw, distance_km, p):
    """Iteratively solve for Gross MW that delivers net_target_mw after losses.
    The circular dependency: Gross → cable loss → Net, where losses depend on Gross.
    Uses simple bisection (no scipy dependency).
    """
    lo, hi = net_target_mw, net_target_mw * 2.0
    for _ in range(60):  # ~18 digits of precision
        mid = (lo + hi) / 2.0
        _, _, net = _compute_cable_and_losses(mid, distance_km, p)
        if net < net_target_mw:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def compute_lcoe_and_cable_loss(distance_km, size_label="1GW"):
    """Compute LCOE, cable loss %, net MW, and gross MW for a given size & distance.
    Returns (lcoe_$/MWh, loss_pct, net_mw, gross_mw).
    """
    p = PLANT_SIZES[size_label]
    net_target = p["net_mw"]
    capex_base = p["capex_base"]
    strike     = p["strike_price"]

    # Solve for Gross MW that yields net_target after cable + substation losses
    gross_mw = _solve_gross_mw(net_target, distance_km, p)
    total_loss_kw, cable_capex, net_mw = _compute_cable_and_losses(
        gross_mw, distance_km, p)

    # Plant CapEx (sum of 6 base items, scaled by gross/net)
    plant_total = sum(capex_base)
    plant_adj   = plant_total * (gross_mw / net_mw)   # F26: oversizing adjustment

    # Total CapEx
    total_capex = plant_adj + cable_capex              # F28

    # Annual delivered energy
    delivered_mwh_yr = net_mw * 8760 * _CF
    delivered_mwh_mo = delivered_mwh_yr / 12           # F40

    # Monthly cost components
    om_fix  = _FOM_KW_YR * net_mw * 1000 / 12
    om_var  = _VOM_MWH * delivered_mwh_mo
    royalty = strike * _ROYALTY_R * delivered_mwh_mo
    tax_ins = (_PTAX + _INS) * (plant_total + cable_capex) / 12
    cap_chg = total_capex * _CRF / 12

    lcoe     = (om_fix + om_var + royalty + tax_ins + cap_chg) / delivered_mwh_mo
    loss_pct = total_loss_kw / (gross_mw * 1000) * 100
    return lcoe, loss_pct, net_mw, gross_mw


def select_plant_size(grid_demand_avg_mw):
    """Pick the largest plant size whose net output fits within grid demand."""
    for label in ["1GW", "250MW", "50MW", "10MW", "2MW"]:
        if grid_demand_avg_mw >= PLANT_SIZES[label]["net_mw"]:
            return label
    return "2MW"  # floor — even the smallest grid gets at least 2 MW

###############################################################################
# SECTION 0c — BA → WHOLESALE HUB MAPPING
###############################################################################
BA_TO_HUB = {
    # ISO-NE → Mass Hub
    "ISNE": "Nepool MH DA LMP Peak",
    # NYISO → no direct ICE hub
    "NYIS": None,
    # PJM footprint → PJM West Hub
    "PJM":  "PJM WH Real Time Peak",
    "AEC":  "PJM WH Real Time Peak",
    "EKPC": "PJM WH Real Time Peak",
    "LGEE": "PJM WH Real Time Peak",
    "OVEC": "PJM WH Real Time Peak",
    "DUK":  "PJM WH Real Time Peak",
    "CPLE": "PJM WH Real Time Peak",
    "CPLW": "PJM WH Real Time Peak",
    "SC":   "PJM WH Real Time Peak",
    "SCEG": "PJM WH Real Time Peak",
    # MISO → Indiana Hub
    "MISO": "Indiana Hub RT Peak",
    "EEI":  "Indiana Hub RT Peak",
    "GLHB": "Indiana Hub RT Peak",
    # ERCOT — no ICE hub in EIA data
    "ERCO": None,
    # SPP — no direct hub
    "SWPP": None,
    # Pacific NW → Mid-C
    "BPAT": "Mid C Peak",
    "AVA":  "Mid C Peak",
    "CHPD": "Mid C Peak",
    "DOPD": "Mid C Peak",
    "GCPD": "Mid C Peak",
    "PGE":  "Mid C Peak",
    "PSEI": "Mid C Peak",
    "SCL":  "Mid C Peak",
    "TPWR": "Mid C Peak",
    "PACW": "Mid C Peak",
    # CAISO → NP-15 (north) / SP-15 (south)
    "CISO": "NP15 EZ Gen DA LMP Peak",
    "BANC": "NP15 EZ Gen DA LMP Peak",
    "TIDC": "NP15 EZ Gen DA LMP Peak",
    "LDWP": "SP15 EZ Gen DA LMP Peak",
    "IID":  "SP15 EZ Gen DA LMP Peak",
    # Southwest → Palo Verde
    "AZPS": "Palo Verde Peak",
    "SRP":  "Palo Verde Peak",
    "TEPC": "Palo Verde Peak",
    "NEVP": "Palo Verde Peak",
    "PNM":  "Palo Verde Peak",
    "WALC": "Palo Verde Peak",
    "EPE":  "Palo Verde Peak",
    "ELE":  "Palo Verde Peak",
    # Mountain / PacifiCorp East → Mid-C proxy
    "PACE": "Mid C Peak",
    "PSCO": "Mid C Peak",
    "WACM": "Mid C Peak",
    "WAUW": "Mid C Peak",
    "IPCO": "Mid C Peak",
    # Southeast — no hub
    "SOCO": None, "TVA": None, "FPL": None, "FPC": None,
    "SEPA": None, "SPA": None, "SEC": None, "FMPP": None,
    "JEA": None, "TAL": None, "TEC": None, "GVL": None, "HST": None,
    # Hawaii — no wholesale hub
    "HEC": None, "HECO": None,
}

ba_code_aliases = {"HEC": "HECO"}

###############################################################################
# SECTION 0d — HELPER FUNCTIONS
###############################################################################
def dist_km(pt, geom):
    """Geodesic distance in km using local azimuthal equidistant projection."""
    lat, lon = pt.y, pt.x
    crs = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
    tf  = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    return shapely_transform(tf, pt).distance(shapely_transform(tf, geom)) / 1000

def haversine_matrix(lons1, lats1, lons2, lats2):
    """Vectorized haversine distance matrix (km).  Shapes: (N,1)×(1,M) → (N,M)."""
    R = 6371.0
    lat1 = np.radians(lats1[:, None])
    lat2 = np.radians(lats2[None, :])
    lon1 = np.radians(lons1[:, None])
    lon2 = np.radians(lons2[None, :])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


###############################################################################
# SECTION 0e — COUNTRY ELECTRICITY CONSUMPTION (TWh/yr)
#              Source: IEA / Ember 2022-2023.  Keys = UPPERCASE Natural Earth
#              110m NAME field.  Used to size plants for non-US grids.
###############################################################################
COUNTRY_CONSUMPTION_TWH = {
    # Large economies
    "UNITED STATES OF AMERICA": 3900, "CHINA": 8850, "INDIA": 1500,
    "RUSSIA": 1050, "JAPAN": 895, "BRAZIL": 615, "CANADA": 560,
    "SOUTH KOREA": 570, "GERMANY": 510, "FRANCE": 445,
    "UNITED KINGDOM": 295, "ITALY": 300, "TAIWAN": 275, "MEXICO": 290,
    "TURKEY": 310, "SPAIN": 245, "AUSTRALIA": 240, "INDONESIA": 290,
    "SAUDI ARABIA": 370, "IRAN": 310, "THAILAND": 200, "EGYPT": 175,
    "POLAND": 165, "VIETNAM": 230, "ARGENTINA": 130, "MALAYSIA": 175,
    "PAKISTAN": 130, "SWEDEN": 130, "NORWAY": 130,
    "UNITED ARAB EMIRATES": 140, "NETHERLANDS": 110, "PHILIPPINES": 105,
    "BELGIUM": 80, "FINLAND": 82, "CZECHIA": 62, "AUSTRIA": 67,
    "SWITZERLAND": 57, "CHILE": 82, "COLOMBIA": 75, "ROMANIA": 52,
    "GREECE": 50, "PORTUGAL": 50, "ISRAEL": 65, "IRELAND": 32,
    "DENMARK": 33, "HUNGARY": 42, "BANGLADESH": 90, "PERU": 55,
    "NEW ZEALAND": 42, "QATAR": 48, "KUWAIT": 70, "IRAQ": 65,
    "NIGERIA": 30, "KAZAKHSTAN": 105, "UKRAINE": 120, "ECUADOR": 27,
    "OMAN": 40, "BULGARIA": 33, "VENEZUELA": 70, "ICELAND": 19,
    "SLOVAKIA": 27, "SERBIA": 33, "CROATIA": 17, "SLOVENIA": 14,
    "LITHUANIA": 12, "LATVIA": 7.5, "ESTONIA": 8.0, "LUXEMBOURG": 6.3,
    # Americas
    "COSTA RICA": 12, "PANAMA": 12, "URUGUAY": 12, "BOLIVIA": 10,
    "PARAGUAY": 15, "GUATEMALA": 12, "HONDURAS": 9.5, "EL SALVADOR": 6.5,
    "NICARAGUA": 4.5, "BELIZE": 0.7, "GUYANA": 1.0, "SURINAME": 2.0,
    "CUBA": 15, "DOMINICAN REP.": 18, "HAITI": 1.5, "JAMAICA": 3.0,
    "PUERTO RICO": 17, "TRINIDAD AND TOBAGO": 9.5, "BAHAMAS": 2.0,
    # Africa
    "SOUTH AFRICA": 210, "ALGERIA": 72, "MOROCCO": 40, "LIBYA": 30,
    "TUNISIA": 18, "KENYA": 12, "ETHIOPIA": 12, "TANZANIA": 8.0,
    "GHANA": 15, "CÔTE D'IVOIRE": 9.0, "CAMEROON": 7.5, "SENEGAL": 5.5,
    "DEM. REP. CONGO": 9.0, "CONGO": 2.5, "MOZAMBIQUE": 14, "ZAMBIA": 14,
    "ZIMBABWE": 10, "SUDAN": 14, "ANGOLA": 12, "UGANDA": 4.0, "GABON": 2.5,
    "BOTSWANA": 3.5, "NAMIBIA": 4.0, "MADAGASCAR": 2.0, "MALAWI": 1.5,
    "MAURITANIA": 1.5, "MALI": 3.5, "BENIN": 1.5, "BURKINA FASO": 2.5,
    "NIGER": 1.5, "TOGO": 1.5, "CHAD": 0.5, "GUINEA": 2.0,
    "SIERRA LEONE": 0.4, "LIBERIA": 0.4, "ERITREA": 0.4, "DJIBOUTI": 0.5,
    "RWANDA": 1.0, "BURUNDI": 0.5, "SOMALIA": 0.4, "SOMALILAND": 0.2,
    "S. SUDAN": 0.3, "LESOTHO": 0.9, "ESWATINI": 1.5, "GAMBIA": 0.3,
    "GUINEA-BISSAU": 0.1, "EQ. GUINEA": 1.0, "CENTRAL AFRICAN REP.": 0.2,
    # Middle East & Central Asia
    "JORDAN": 19, "LEBANON": 7.0, "SYRIA": 12, "YEMEN": 3.5,
    "PALESTINE": 1.5, "GEORGIA": 13, "ARMENIA": 6.5, "AZERBAIJAN": 24,
    "UZBEKISTAN": 60, "TURKMENISTAN": 22, "TAJIKISTAN": 17,
    "KYRGYZSTAN": 14, "AFGHANISTAN": 5.5,
    # East & Southeast Asia
    "MYANMAR": 24, "CAMBODIA": 10, "LAOS": 7.0, "NORTH KOREA": 16,
    "MONGOLIA": 8.5, "NEPAL": 8.0, "SRI LANKA": 16, "BRUNEI": 4.0,
    "BHUTAN": 2.5, "TIMOR-LESTE": 0.3,
    # Europe (remaining)
    "BELARUS": 37, "MOLDOVA": 4.5, "MONTENEGRO": 3.0,
    "NORTH MACEDONIA": 6.5, "BOSNIA AND HERZ.": 12, "ALBANIA": 7.5,
    "KOSOVO": 5.5,
    # Pacific Islands
    "FIJI": 0.95, "PAPUA NEW GUINEA": 4.0, "SOLOMON IS.": 0.1,
    "VANUATU": 0.06, "NEW CALEDONIA": 3.0,
    # Other
    "GREENLAND": 0.5, "FALKLAND IS.": 0.02, "N. CYPRUS": 1.0,
    "CYPRUS": 4.5, "W. SAHARA": 0.1, "ANTARCTICA": 0.0,
}


def get_grid_demand_mw(ba_code, country_name, is_us, ba_demand_map_ref=None):
    """Return average baseload demand in MW for plant sizing.
    US: uses BA-level EIA-861 baseload demand.
    Non-US: uses country-level total consumption × baseload factor.
    """
    if is_us and ba_demand_map_ref is not None:
        # ba_demand_map already contains baseload-adjusted MWh/yr
        demand_mwh = ba_demand_map_ref.get(ba_code)
        if demand_mwh is None:
            alias = ba_code_aliases.get(ba_code)
            if alias:
                demand_mwh = ba_demand_map_ref.get(alias)
        if demand_mwh is not None and not np.isnan(demand_mwh):
            return demand_mwh / 8760   # MWh/yr → avg MW
    # Non-US: country-level
    cn_upper = str(country_name).upper()
    twh = COUNTRY_CONSUMPTION_TWH.get(cn_upper)
    if twh is not None and twh > 0:
        return twh * 1e6 / 8760 * BASELOAD_FACTOR
    return 1000  # default to 1GW if unknown (conservative)


###############################################################################
# SECTION 1 — LOAD VENT DATA
###############################################################################
print("=" * 80)
print("SECTION 1: LOADING HYDROTHERMAL VENT DATA (>= 200 C)")
print("=" * 80)

vent_path = BASE_DIR / "hydrovent.csv"
if not vent_path.exists():
    alt = (BASE_DIR / "site-identification" /
           "site-identification-shiny-app" / "data" /
           "vent_fields_all_20200325cleansorted.csv")
    if alt.exists():
        raw = pd.read_csv(alt)
        raw.columns = (raw.columns.str.lower()
                       .str.replace(r"[^a-z0-9]+", "_", regex=True)
                       .str.strip("_"))
    else:
        sys.exit("ERROR: Cannot find vent data.")
else:
    raw = pd.read_csv(vent_path)

if "maximum_temperature" not in raw.columns:
    raw.columns = (raw.columns.str.lower()
                   .str.replace(r"[^a-z0-9]+", "_", regex=True)
                   .str.strip("_"))

vents = raw[raw["maximum_temperature"] >= 200].copy()
vents = vents[
    vents["latitude"].between(-90, 90) & vents["longitude"].between(-180, 180)
].reset_index(drop=True)

gdf_vents = gpd.GeoDataFrame(
    vents, geometry=gpd.points_from_xy(vents["longitude"], vents["latitude"]),
    crs="EPSG:4326")
print(f"  Loaded {len(gdf_vents)} vents >= 200 C")

###############################################################################
# SECTION 2 — LOAD EIA DATA (BA boundaries, wholesale prices, demand)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 2: LOADING EIA GRID MARKET DATA")
print("=" * 80)

# 2a. Balancing Authority boundaries
ba_gdf = gpd.read_file(DATA_DIR / "eia_balancing_authorities.geojson")
print(f"  Loaded {len(ba_gdf)} Balancing Authority polygons")

# 2b. EIA ICE wholesale hub prices (2025 final)
ws_raw = pd.read_excel(DATA_DIR / "ice_electric_wholesale_2025final.xlsx")
ws_raw["price"]  = pd.to_numeric(ws_raw["Wtd avg price $/MWh"], errors="coerce")
ws_raw["volume"] = pd.to_numeric(ws_raw["Daily volume MWh"], errors="coerce")
ws_clean = ws_raw.dropna(subset=["price", "volume"])
ws_clean = ws_clean[ws_clean["volume"] > 0]

hub_prices = {}
for hub in ws_clean["Price hub"].unique():
    h = ws_clean[ws_clean["Price hub"] == hub]
    vwap = (h["price"] * h["volume"]).sum() / h["volume"].sum()
    hub_prices[hub] = vwap
    print(f"    {hub}: ${vwap:.2f}/MWh")

# 2c. EIA Form 861 — demand by BA
sales_861 = pd.read_excel(DATA_DIR / "Sales_Ult_Cust_2024.xlsx", header=2)
sales_861["total_mwh"]   = pd.to_numeric(sales_861["Megawatthours.4"], errors="coerce")
sales_861["total_rev_k"] = pd.to_numeric(sales_861["Thousand Dollars.4"], errors="coerce")

demand_by_ba = sales_861.groupby("BA Code").agg(
    total_demand_mwh=("total_mwh", "sum"),
    total_revenue_k=("total_rev_k", "sum"),
).reset_index()
demand_by_ba["implied_retail_MWh"] = (
    demand_by_ba["total_revenue_k"] / demand_by_ba["total_demand_mwh"] * 1000
)
demand_by_ba["baseload_demand_mwh"] = demand_by_ba["total_demand_mwh"] * BASELOAD_FACTOR

print(f"  EIA-861: {len(demand_by_ba)} BAs with demand data")
print(f"  Total US demand: {demand_by_ba['total_demand_mwh'].sum() / 1e9:.1f} TWh")

# 2d. Global country-level prices (for non-US vents)
world = gpd.read_file(
    "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip")
world["cn"] = world["NAME"].str.upper()

globpetro = pd.read_csv(DATA_DIR / "globalpetro_retail.csv")
globpetro["cn"] = (globpetro["Countries"]
    .replace("USA", "United States of America")
    .str.upper()
    .str.replace("&", "AND", regex=False))           # fix "Trinidad & Tobago" → AND
google_ws = pd.read_csv(DATA_DIR / "WholesaleEstimates.csv")
google_ws["Name"] = google_ws["Name"].replace("USA", "United States of America")
for col in ["RetailPrice", "WholesalePrice"]:
    google_ws[col] = pd.to_numeric(
        google_ws[col].astype(str).str.replace("$", "", regex=False), errors="coerce")
google_ws["cn"] = google_ws["Name"].str.upper()
google_ws["WholesalePrice_MWh"] = google_ws["WholesalePrice"] * 1000

# ── Grid-class-specific wholesale-to-retail ratios ──────────────────────────
# Replaces the flat 0.45 assumption for Tier 2 (globpetro) countries.
# Ratios are based on the grid classification framework used in
# WholesaleEstimates.csv, calibrated with actual market data where available.
#
# Grid classes & typical ratios:
#   Deregulated/Green (high tax):   0.20–0.30  (heavy taxes/levies on retail)
#   Industrial/Fossil Heavy:        0.40–0.55  (moderate tax, regulated)
#   State-regulated (developing):   0.55–0.70  (thin/absent wholesale market)
#   Oil/Diesel Dependent:           0.65–0.80  (generation-dominated cost)
#
# Sources: WholesaleEstimates.csv grid classes, EMBER 2024, Eurostat,
#          EPIAS (Turkey), HUPX (Hungary), KEPCO (South Korea), ALPEX (Albania),
#          Climatescope 2024, IEA Energy Prices 2024
COUNTRY_WS_RATIO = {
    # ── Balkans / SE Europe: Industrial/Fossil, deregulated-ish ──
    "ALBANIA":              0.50,    # ALPEX DAM avg ~€90/MWh vs retail ~€127 → ~0.50
    "BOSNIA AND HERZ.":     0.50,    # Similar to Albania, regulated + SEEPEX coupling
    "SERBIA":               0.50,    # SEEPEX wholesale ~€100/MWh vs retail €135
    "NORTH MACEDONIA":      0.50,    # Balkan regional; coupled with HUPX/SEEPEX
    "MONTENEGRO":           0.50,    # Small market, Balkan regional pricing
    "KOSOVO":               0.50,    # ALPEX coupled market with Albania

    # ── EU Central/Eastern: Industrial/Fossil Heavy ──
    "HUNGARY":              0.50,    # HUPX 2024 avg ~€95/MWh vs retail €174 → ~0.55
    "TURKEY":               0.55,    # EPIAS 2024 avg $91/MWh vs retail $104 → ~0.87
                                     # but Turkey's retail is artificially suppressed;
                                     # use 0.55 for industrial-heavy regulated market
    "UKRAINE":              0.55,    # State-regulated, wartime subsidies
    "GEORGIA":              0.30,    # 80%+ hydro, low taxes (Deregulated/Green Hydro class)

    # ── East Asia: regulated, state-utility dominated ──
    "SOUTH KOREA":          0.65,    # KEPCO SMP ~KRW126 vs industrial KRW155 → ~0.81
                                     # but household retail much higher; use 0.65 (IEA)
    "TAIWAN":               0.60,    # Taipower regulated; wholesale ~NT$2.3 vs retail
                                     # NT$3.76 → ~0.61. Industrial/Fossil Heavy

    # ── Middle East / North Africa: fossil-subsidized ──
    "EGYPT":                0.40,    # Heavily subsidized, state-set tariffs
    "IRAQ":                 0.40,    # Massive fuel subsidies, state grid
    "SYRIA":                0.40,    # Subsidized, conflict-disrupted
    "JORDAN":               0.50,    # Moderate subsidies, partly deregulated
    "MOROCCO":              0.50,    # ONEE regulated; industrial MAD 0.61–1.33/kWh
    "TUNISIA":              0.50,    # State utility STEG, moderate subsidies

    # ── Latin America / Caribbean ──
    "HONDURAS":             0.55,    # MER spot wholesale ~$120–150/MWh vs retail $235
    "PANAMA":               0.55,    # MER coupled, wholesale ~$100–130/MWh
    "CUBA":                 0.40,    # State-controlled, heavily subsidized retail
    "TRINIDAD AND TOBAGO":  0.60,    # Gas-dependent island; oil/diesel class
    "SURINAME":             0.55,    # State utility EBS, regulated

    # ── Other ──
    "LIBERIA":              0.45,    # Updated ratio (was hardcoded to 0.45 anyway)
    "NORTH KOREA":          0.70,    # State-controlled, minimal markup
    "PALESTINE":            0.55,    # Israel-dependent grid, regulated
    "N. CYPRUS":            0.60,    # Turkey-connected, diesel supplemented
}

# ── Manual wholesale prices for countries missing from BOTH price CSVs ──────
# These are direct estimates from research, not derived from retail × ratio.
# Sources: World Bank, IEA, Climatescope, regional exchange data
MANUAL_WHOLESALE = {
    "LIBERIA":              (212.0,   "manual (World Bank retail×0.45)"),
    "CÔTE D'IVOIRE":        ( 55.0,   "manual (IEA/WB ~$120/MWh retail × 0.45)"),
    "GUINEA":               ( 72.0,   "manual (WB ~$160/MWh retail × 0.45)"),
    "GUYANA":               ( 85.0,   "manual (GPL tariff ~$190/MWh × 0.45)"),
    "NORTH MACEDONIA":      ( 85.0,   "manual (Balkan regional ~€80/MWh)"),
    "KOSOVO":               ( 90.0,   "manual (ALPEX 2024 ~€90/MWh)"),
    "MONTENEGRO":           ( 85.0,   "manual (Balkan regional ~€80/MWh)"),
    "PALESTINE":            ( 70.0,   "manual (IEC tariff-based)"),
    "N. CYPRUS":            (100.0,   "manual (Turkey-connected, diesel backup)"),
    "NORTH KOREA":          ( 50.0,   "manual (minimal market, state-set)"),
    "PUERTO RICO":          ( 90.0,   "manual (LUMA ~$200/MWh retail × 0.45)"),
    "SOLOMON IS.":          (250.0,   "manual (diesel island, high cost)"),
    "SOLOMON ISLANDS":      (250.0,   "manual (diesel island, high cost)"),
    "NEW CALEDONIA":        (120.0,   "manual (French territory, diesel/nickel)"),
    # Antarctica: no commercial electricity market — intentionally stays NaN
}

###############################################################################
# SECTION 3 — LOAD EIA-860 POWER PLANTS AS GRID INTERCONNECTION POINTS
###############################################################################
print("\n" + "=" * 80)
print("SECTION 3: LOADING EIA-860 POWER PLANTS (GRID INTERCONNECTION)")
print("=" * 80)

# EIA Form 860 has lat/lon, grid voltage, and BA code for every US power plant
# ≥1 MW.  Power plants are connected to the grid, making them natural proxy
# points for grid interconnection.  This is far more complete than HIFLD
# substations (which require authentication to download nationally).

import zipfile as _zipfile

eia860_zip = DATA_DIR / EIA860_ZIP
if not eia860_zip.exists():
    print("  Downloading EIA-860 2024 data...")
    url_860 = "https://www.eia.gov/electricity/data/eia860/xls/eia8602024.zip"
    req = Request(url_860, headers={"User-Agent": "Mozilla/5.0"})
    resp = urlopen(req, timeout=120)
    with open(eia860_zip, "wb") as f:
        f.write(resp.read())
    print(f"  Downloaded EIA-860 to {eia860_zip.name}")

with _zipfile.ZipFile(eia860_zip) as z:
    plants_df = pd.read_excel(z.open(EIA860_PLANT_SHEET), header=1)

# Clean key columns
plants_df["Latitude"]  = pd.to_numeric(plants_df["Latitude"], errors="coerce")
plants_df["Longitude"] = pd.to_numeric(plants_df["Longitude"], errors="coerce")
plants_df["Grid Voltage (kV)"] = pd.to_numeric(plants_df["Grid Voltage (kV)"], errors="coerce")

# Filter: valid lat/lon, grid voltage >= 69 kV (transmission-level)
plants_valid = plants_df.dropna(subset=["Latitude", "Longitude"]).copy()
plants_hv = plants_valid[plants_valid["Grid Voltage (kV)"] >= SUBSTATION_MIN_KV].copy()
print(f"  Total EIA-860 plants: {len(plants_df)}")
print(f"  Plants with valid coords: {len(plants_valid)}")
print(f"  Plants at >= {SUBSTATION_MIN_KV} kV grid voltage: {len(plants_hv)}")
print(f"  States covered: {plants_hv['State'].nunique()}")

# Build GeoDataFrame
plants_gdf = gpd.GeoDataFrame(
    plants_hv,
    geometry=gpd.points_from_xy(plants_hv["Longitude"], plants_hv["Latitude"]),
    crs="EPSG:4326"
)

# --- 3b. Load NE 10m coastline for coastal-distance filtering ---
print("  Loading Natural Earth 10m coastline...")
coastline_10m = gpd.read_file(
    "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip")
print(f"  Loaded {len(coastline_10m)} coastline segments")

# --- 3c. Filter to coastal plants (within 50 km of coast) ---
print(f"  Filtering plants within {COAST_BUFFER_KM} km of coastline...")

coast_tree = STRtree(coastline_10m.geometry.values)
coast_geoms_arr = np.array(coastline_10m.geometry.values)

coast_dists_km = []
for i in range(len(plants_gdf)):
    if i % 500 == 0:
        print(f"    Plant {i}/{len(plants_gdf)}...")
    pt = plants_gdf.geometry.iloc[i]

    # STRtree nearest in 4326, then local projection for accurate distance
    nearest_idx = coast_tree.nearest(pt)
    nearest_seg = coast_geoms_arr[nearest_idx]

    lat, lon = pt.y, pt.x
    crs_str = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
    tf = pyproj.Transformer.from_crs("EPSG:4326", crs_str, always_xy=True).transform
    pt_local  = shapely_transform(tf, pt)
    seg_local = shapely_transform(tf, nearest_seg)
    coast_dists_km.append(pt_local.distance(seg_local) / 1000.0)

plants_gdf["coast_dist_km"] = coast_dists_km
coastal_plants = plants_gdf[plants_gdf["coast_dist_km"] <= COAST_BUFFER_KM].copy()
print(f"  Coastal plants (within {COAST_BUFFER_KM} km): {len(coastal_plants)}")

# --- 3d. BA assignment ---
# EIA-860 already has BA code!  Use it directly instead of spatial join.
coastal_plants["BA_Abbrev"] = coastal_plants["Balancing Authority Code"]
coastal_plants["BAL_AUTH"]  = coastal_plants["Balancing Authority Name"]

# For plants with missing BA, fall back to spatial join
no_ba_mask = coastal_plants["BA_Abbrev"].isna()
if no_ba_mask.sum() > 0:
    print(f"    {no_ba_mask.sum()} plants missing BA — assigning by location...")
    ba_tree = STRtree(ba_gdf.geometry.values)
    for idx in coastal_plants[no_ba_mask].index:
        pt = coastal_plants.loc[idx, "geometry"]
        nearest_ba = ba_tree.nearest(pt)
        coastal_plants.loc[idx, "BA_Abbrev"] = ba_gdf.iloc[nearest_ba]["BA_Abbrev"]
        coastal_plants.loc[idx, "BAL_AUTH"]  = ba_gdf.iloc[nearest_ba]["BAL_AUTH"]

# Rename columns for compatibility with rest of script
subs_with_ba = coastal_plants.rename(columns={
    "Plant Name": "NAME",
    "Grid Voltage (kV)": "MAX_VOLT",
}).reset_index(drop=True)

print(f"  Final coastal grid points with BA: {len(subs_with_ba)}")
ba_counts = subs_with_ba["BA_Abbrev"].value_counts()
print(f"  Top BAs: {dict(ba_counts.head(8))}")
print(f"  States: {sorted(subs_with_ba['State'].unique())}")

###############################################################################
# SECTION 4 — COUNTRY ASSIGNMENT + VENT → NEAREST SUBSTATION
###############################################################################
print("\n" + "=" * 80)
print("SECTION 4: VENT → SUBSTATION ROUTING & COUNTRY ASSIGNMENT")
print("=" * 80)

# 4a. Candidate country identification (multi-country per vent)
# Each vent is evaluated against ALL countries within MAX_CABLE_DISTANCE_KM.
ws_world = world.copy()
ws_world["geometry"] = ws_world["geometry"].simplify(0.01).buffer(0)

# Pre-build spatial index of country polygons
world_geoms_arr = ws_world.geometry.values
world_tree = STRtree(world_geoms_arr)

print(f"  Finding candidate countries within {MAX_CABLE_DISTANCE_KM} km of each vent...")
vent_country_rows = []
for i in range(len(gdf_vents)):
    pt = gdf_vents.geometry.iloc[i]
    vent_idx = gdf_vents.index[i]

    # STRtree pre-filter: generous buffer in degrees (~20° ≈ 2200 km at equator)
    candidates = world_tree.query(pt.buffer(20))

    found_any = False
    for c_pos in candidates:
        c_geom = world_geoms_arr[c_pos]
        d_km_val = dist_km(pt, c_geom)
        if d_km_val <= MAX_CABLE_DISTANCE_KM:
            c_row = ws_world.iloc[c_pos]
            vent_country_rows.append({
                "vent_idx": vent_idx,
                "vent_i": i,
                "country_name": c_row["NAME"],
                "country_iso3": c_row["ISO_A3"] if "ISO_A3" in ws_world.columns else "",
                "shore_distance_km": d_km_val,
            })
            found_any = True

    # Fallback: if no country within range, keep nearest one
    if not found_any:
        d = ws_world.geometry.distance(pt)
        mi = d.idxmin()
        vent_country_rows.append({
            "vent_idx": vent_idx,
            "vent_i": i,
            "country_name": ws_world.loc[mi, "NAME"],
            "country_iso3": ws_world.loc[mi, "ISO_A3"] if "ISO_A3" in ws_world.columns else "",
            "shore_distance_km": dist_km(pt, ws_world.loc[mi, "geometry"]),
        })

pairs_df = pd.DataFrame(vent_country_rows)
n_pairs = len(pairs_df)
n_vents = len(gdf_vents)
print(f"  Candidate vent-country pairs: {n_pairs} "
      f"(avg {n_pairs / n_vents:.1f} countries per vent)")

# 4b. Cable distance per vent-country pair
# US-targeted pairs route to nearest coastal substation; non-US use shore distance
print("  Computing cable distances for all pairs...")

subs_with_ba = subs_with_ba.reset_index(drop=True)
sub_tree = STRtree(subs_with_ba.geometry.values)

cable_dists_p, sub_names_p, sub_lats_p, sub_lons_p, sub_kvs_p = [], [], [], [], []
ba_codes_p, ba_names_p = [], []

for pair_i, (_, pair) in enumerate(pairs_df.iterrows()):
    if pair_i % 100 == 0 and pair_i > 0:
        print(f"    {pair_i}/{n_pairs}...")
    i = pair["vent_i"]
    pt = gdf_vents.geometry.iloc[i]
    country = pair["country_name"]

    if "United States" in str(country) and len(subs_with_ba) > 0:
        # US: route to nearest coastal substation
        nearest_pos = sub_tree.nearest(pt)
        sub_row = subs_with_ba.iloc[nearest_pos]
        cable_km = dist_km(pt, sub_row["geometry"])

        cable_dists_p.append(cable_km)
        sub_names_p.append(sub_row.get("NAME", ""))
        sub_lats_p.append(sub_row.get("LATITUDE", np.nan))
        sub_lons_p.append(sub_row.get("LONGITUDE", np.nan))
        sub_kvs_p.append(sub_row.get("MAX_VOLT", np.nan))
        ba_codes_p.append(sub_row.get("BA_Abbrev", ""))
        ba_names_p.append(sub_row.get("BAL_AUTH", ""))
    else:
        # Non-US: cable to that country's coastline (shore_distance_km)
        cable_dists_p.append(pair["shore_distance_km"])
        sub_names_p.append("")
        sub_lats_p.append(np.nan)
        sub_lons_p.append(np.nan)
        sub_kvs_p.append(np.nan)
        ba_near = ba_gdf.geometry.distance(pt).idxmin()
        ba_codes_p.append(ba_gdf.loc[ba_near, "BA_Abbrev"])
        ba_names_p.append(ba_gdf.loc[ba_near, "BAL_AUTH"])

pairs_df["cable_distance_km"]  = cable_dists_p
pairs_df["nearest_substation"] = sub_names_p
pairs_df["substation_lat"]     = sub_lats_p
pairs_df["substation_lon"]     = sub_lons_p
pairs_df["substation_kv"]      = sub_kvs_p
pairs_df["ba_code"]            = ba_codes_p
pairs_df["ba_name"]            = ba_names_p

###############################################################################
# SECTION 5 — WHOLESALE PRICE RESOLUTION (per vent-country pair)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 5: RESOLVING WHOLESALE PRICES (MULTI-COUNTRY)")
print("=" * 80)

def get_wholesale_for_ba(ba_code):
    """Resolve wholesale $/MWh for a given BA code."""
    hub = BA_TO_HUB.get(ba_code)
    if hub and hub in hub_prices:
        return hub_prices[hub], hub
    lookup_code = ba_code
    row = demand_by_ba[demand_by_ba["BA Code"] == lookup_code]
    if row.empty:
        alias = ba_code_aliases.get(ba_code)
        if alias:
            row = demand_by_ba[demand_by_ba["BA Code"] == alias]
            lookup_code = alias
    if len(row) and pd.notna(row.iloc[0]["implied_retail_MWh"]):
        return row.iloc[0]["implied_retail_MWh"] * 0.45, f"861-retail×0.45 ({lookup_code})"
    return np.nan, None

ws_prices_p, ws_sources_p = [], []
for _, pair in pairs_df.iterrows():
    country = pair["country_name"]
    if "United States" in str(country):
        p, s = get_wholesale_for_ba(pair["ba_code"])
    else:
        cn = str(country).upper()
        row = google_ws[google_ws["cn"] == cn]
        if len(row) and pd.notna(row.iloc[0]["WholesalePrice_MWh"]):
            p, s = row.iloc[0]["WholesalePrice_MWh"], "google_ws"
        else:
            gp = globpetro[globpetro["cn"] == cn]
            if len(gp) and pd.notna(gp.iloc[0]["Avg_MWh"]):
                ratio = COUNTRY_WS_RATIO.get(cn, 0.45)
                p = gp.iloc[0]["Avg_MWh"] * ratio
                s = f"globpetro×{ratio:.2f}"
            elif cn in MANUAL_WHOLESALE:
                p, s = MANUAL_WHOLESALE[cn]
            else:
                p, s = np.nan, None
    ws_prices_p.append(p)
    ws_sources_p.append(s)

pairs_df["wholesale_MWh"]    = ws_prices_p
pairs_df["wholesale_source"] = ws_sources_p

###############################################################################
# SECTION 6 — COMPUTE LCOE (per vent-country pair, market-adaptive sizing)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 6: COMPUTING LCOE (MULTI-COUNTRY, MARKET-ADAPTIVE SIZING)")
print("=" * 80)

# Build BA demand map for US sizing
ba_demand_map = demand_by_ba.set_index("BA Code")["baseload_demand_mwh"].to_dict()

lcoe_p, loss_p, net_p, gross_p, size_p, demand_p = [], [], [], [], [], []

for _, pair in pairs_df.iterrows():
    dkm = pair["cable_distance_km"]
    if pd.isna(dkm) or dkm <= 0:
        lcoe_p.append(np.nan); loss_p.append(np.nan)
        net_p.append(np.nan); gross_p.append(np.nan)
        size_p.append(""); demand_p.append(np.nan)
        continue

    is_us = "United States" in str(pair["country_name"])
    demand_mw = get_grid_demand_mw(
        pair["ba_code"], pair["country_name"], is_us, ba_demand_map)
    size_label = select_plant_size(demand_mw)

    lcoe, loss_pct, net_mw, gross_mw = compute_lcoe_and_cable_loss(dkm, size_label)
    lcoe_p.append(lcoe); loss_p.append(loss_pct)
    net_p.append(net_mw); gross_p.append(gross_mw)
    size_p.append(size_label); demand_p.append(demand_mw)

pairs_df["lcoe_MWh"]           = lcoe_p
pairs_df["cable_loss_pct"]     = loss_p
pairs_df["net_power_mw"]       = net_p
pairs_df["gross_power_mw"]     = gross_p
pairs_df["plant_size"]         = size_p
pairs_df["grid_demand_avg_mw"] = demand_p
pairs_df["cost_advantage"]     = pairs_df["wholesale_MWh"] - pairs_df["lcoe_MWh"]

# ── 6b. Select best market per vent ──────────────────────────────────────────
# Best = highest cost_advantage (most profitable). If all unprofitable,
# pick the least negative (closest to break-even).
print("  Selecting best market per vent...")

def _select_best_pair(grp):
    """Pick the best vent-country pair from a group sharing the same vent."""
    valid = grp[grp["cost_advantage"].notna()]
    if len(valid):
        return valid.loc[valid["cost_advantage"].idxmax()]
    return grp.iloc[0]

best_pairs = (pairs_df.groupby("vent_idx", group_keys=False)
              .apply(_select_best_pair)
              .reset_index(drop=True))

# Also identify the geographically nearest country for diagnostics
nearest_country_per_vent = (pairs_df.sort_values("shore_distance_km")
                            .drop_duplicates("vent_idx", keep="first")
                            .set_index("vent_idx")["country_name"])

# Merge best-pair results back into gdf_vents (same column names, one row per vent)
best_map = best_pairs.set_index("vent_idx")

gdf_vents["nearest_country"]    = gdf_vents.index.map(best_map["country_name"])
gdf_vents["nearest_iso3"]       = gdf_vents.index.map(best_map["country_iso3"])
gdf_vents["shore_distance_km"]  = gdf_vents.index.map(best_map["shore_distance_km"])
gdf_vents["cable_distance_km"]  = gdf_vents.index.map(best_map["cable_distance_km"])
gdf_vents["nearest_substation"] = gdf_vents.index.map(best_map["nearest_substation"])
gdf_vents["substation_lat"]     = gdf_vents.index.map(best_map["substation_lat"])
gdf_vents["substation_lon"]     = gdf_vents.index.map(best_map["substation_lon"])
gdf_vents["substation_kv"]      = gdf_vents.index.map(best_map["substation_kv"])
gdf_vents["ba_code"]            = gdf_vents.index.map(best_map["ba_code"])
gdf_vents["ba_name"]            = gdf_vents.index.map(best_map["ba_name"])
gdf_vents["wholesale_MWh"]      = gdf_vents.index.map(best_map["wholesale_MWh"])
gdf_vents["wholesale_source"]   = gdf_vents.index.map(best_map["wholesale_source"])
gdf_vents["lcoe_MWh"]           = gdf_vents.index.map(best_map["lcoe_MWh"])
gdf_vents["cable_loss_pct"]     = gdf_vents.index.map(best_map["cable_loss_pct"])
gdf_vents["net_power_mw"]       = gdf_vents.index.map(best_map["net_power_mw"])
gdf_vents["gross_power_mw"]     = gdf_vents.index.map(best_map["gross_power_mw"])
gdf_vents["plant_size"]         = gdf_vents.index.map(best_map["plant_size"])
gdf_vents["grid_demand_avg_mw"] = gdf_vents.index.map(best_map["grid_demand_avg_mw"])
gdf_vents["cost_advantage"]     = gdf_vents.index.map(best_map["cost_advantage"])

# Diagnostic: which vents got reassigned to a different country than nearest?
print(f"\n  Vents where best market ≠ nearest country:")
n_reassigned = 0
for vent_idx in gdf_vents.index:
    nearest_cn = nearest_country_per_vent.get(vent_idx, "")
    best_cn = gdf_vents.loc[vent_idx, "nearest_country"]
    if nearest_cn and best_cn and nearest_cn != best_cn:
        n_reassigned += 1
        print(f"    {gdf_vents.loc[vent_idx, 'name_id']:35s}  "
              f"nearest={nearest_cn:25s} → best={best_cn}")
if n_reassigned == 0:
    print(f"    (none — all vents connect to nearest country)")
print(f"  Total reassigned: {n_reassigned}/{len(gdf_vents)}")

# Wholesale NaN report
_ws_nan = gdf_vents[gdf_vents["wholesale_MWh"].isna()]
if len(_ws_nan):
    print(f"\n  Wholesale NaN for {len(_ws_nan)} vents (expected: Antarctica only):")
    for _, _r in _ws_nan.iterrows():
        print(f"    {_r['name_id']:35s} [{_r['nearest_country']}]")

# ── 6c. Save full vent-country pairs for transparency ────────────────────────
pairs_out = pairs_df.merge(
    gdf_vents[["name_id", "latitude", "longitude", "maximum_temperature", "ocean"]],
    left_on="vent_idx", right_index=True, how="left")
pairs_out["is_best"] = False
for _, bp in best_pairs.iterrows():
    mask = ((pairs_out["vent_idx"] == bp["vent_idx"]) &
            (pairs_out["country_name"] == bp["country_name"]))
    pairs_out.loc[mask, "is_best"] = True

pairs_csv = OUTPUT_DIR / "vent_country_pairs.csv"
pairs_out.drop(columns=["vent_i"], errors="ignore").to_csv(pairs_csv, index=False)
print(f"  Saved all {len(pairs_out)} vent-country pairs → {pairs_csv}")

# Summary stats
n = gdf_vents["lcoe_MWh"].notna().sum()
print(f"\n  LCOE computed for {n}/{len(gdf_vents)} vents")
ok = gdf_vents["lcoe_MWh"].dropna()
if len(ok):
    print(f"  LCOE range: ${ok.min():.2f} – ${ok.max():.2f}/MWh")
    print(f"  Cable loss range: {gdf_vents['cable_loss_pct'].dropna().min():.1f}% – "
          f"{gdf_vents['cable_loss_pct'].dropna().max():.1f}%")

# Print plant size distribution
size_counts = gdf_vents[gdf_vents["plant_size"] != ""]["plant_size"].value_counts()
print(f"  Plant size distribution:")
for sz, cnt in size_counts.items():
    print(f"    {sz}: {cnt} vents")

###############################################################################
# SECTION 7 — SAVE ALL VENTS
###############################################################################
out_all = OUTPUT_DIR / "vents_with_lcoe_v3.csv"
gdf_vents.drop(columns="geometry").to_csv(out_all, index=False)
print(f"\n  Saved → {out_all}")

###############################################################################
# SECTION 8 — US RESULTS TABLE
###############################################################################
print("\n" + "=" * 80)
print("SECTION 8: UNITED STATES RESULTS")
print("=" * 80)

us = gdf_vents[gdf_vents["nearest_country"].str.contains("United States", na=False)].copy()
cols = ["name_id", "maximum_temperature", "latitude", "longitude",
        "cable_distance_km", "shore_distance_km",
        "nearest_substation", "substation_kv",
        "ba_code", "ba_name",
        "plant_size", "grid_demand_avg_mw", "gross_power_mw",
        "lcoe_MWh", "cable_loss_pct", "net_power_mw",
        "wholesale_MWh", "wholesale_source", "cost_advantage"]
cols = [c for c in cols if c in us.columns]

print(f"\n  US Vent Sites: {len(us)}")
if len(us):
    print(us[cols].sort_values("lcoe_MWh").to_string(index=False))
    us[cols].sort_values("lcoe_MWh").to_csv(OUTPUT_DIR / "us_vents_lcoe.csv", index=False)

###############################################################################
# SECTION 9 — COASTAL LCOE HEATMAP
###############################################################################
print("\n" + "=" * 80)
print("SECTION 9: COASTAL LCOE HEATMAP")
print("=" * 80)

# 9a. Filter coastline to US bounding box
print("  Filtering coastline to US bounding box...")
us_box = box(US_BBOX[0], US_BBOX[1], US_BBOX[2], US_BBOX[3])
us_coast = coastline_10m[coastline_10m.intersects(us_box)].copy()
# Clip to bbox
us_coast = gpd.clip(us_coast, us_box)
print(f"  US coastline segments: {len(us_coast)}")

# 9b. Sample coastline every 25 km
print(f"  Sampling coastline every {COASTAL_SAMPLE_KM} km...")
us_coast_proj = us_coast.to_crs("EPSG:5070")

sample_points = []
sample_meta = []  # track which segment and fraction
for seg_i, line in enumerate(us_coast_proj.geometry):
    if line.is_empty:
        continue
    length_m = line.length
    n_pts = max(1, int(length_m / (COASTAL_SAMPLE_KM * 1000)))
    for j in range(n_pts + 1):
        frac = j / max(n_pts, 1)
        pt = line.interpolate(frac, normalized=True)
        sample_points.append(pt)

sample_gdf = gpd.GeoDataFrame(geometry=sample_points, crs="EPSG:5070")
sample_gdf = sample_gdf.to_crs("EPSG:4326")
print(f"  Generated {len(sample_gdf)} coastal sample points")

# 9c. Compute minimum LCOE at each coastal point (vectorized haversine)
#     Now uses market-appropriate plant sizing per coastal point's BA
print("  Computing LCOE matrix (vectorized haversine)...")

coast_lons = sample_gdf.geometry.x.values
coast_lats = sample_gdf.geometry.y.values
vent_lons  = gdf_vents.geometry.x.values
vent_lats  = gdf_vents.geometry.y.values

# Distance matrix: (N_coast, N_vents)
dist_matrix = haversine_matrix(coast_lons, coast_lats, vent_lons, vent_lats)

# Find best (nearest) vent for each coastal point
best_vent_idx = dist_matrix.argmin(axis=1)
best_dists    = dist_matrix[np.arange(len(dist_matrix)), best_vent_idx]

sample_gdf["best_vent_idx"]      = best_vent_idx
sample_gdf["best_vent_name"]     = gdf_vents["name_id"].values[best_vent_idx]
sample_gdf["best_vent_dist_km"]  = best_dists
sample_gdf["best_vent_temp"]     = gdf_vents["maximum_temperature"].values[best_vent_idx]

# NOTE: LCOE computation deferred until after BA assignment (9d) so we can
# determine the market-appropriate plant size for each coastal point.

# 9d. Assign each coastal point to its BA
print("  Assigning coastal points to BAs...")
sample_with_ba = gpd.sjoin(
    sample_gdf, ba_gdf[["BA_Abbrev", "BAL_AUTH", "geometry"]],
    how="left", predicate="within"
)
sample_with_ba = sample_with_ba[~sample_with_ba.index.duplicated(keep="first")]

# Fallback for coastal points outside BA polygons (common — coast is the edge)
no_ba = sample_with_ba["BA_Abbrev"].isna()
if no_ba.sum() > 0:
    print(f"    {no_ba.sum()} coastal points outside BAs — assigning nearest...")
    ba_tree2 = STRtree(ba_gdf.geometry.values)
    ba_geoms2 = ba_gdf.geometry.values
    for idx in sample_with_ba[no_ba].index:
        pt = sample_with_ba.loc[idx, "geometry"]
        nearest_ba = ba_tree2.nearest(pt)
        sample_with_ba.loc[idx, "BA_Abbrev"] = ba_gdf.iloc[nearest_ba]["BA_Abbrev"]
        sample_with_ba.loc[idx, "BAL_AUTH"]  = ba_gdf.iloc[nearest_ba]["BAL_AUTH"]

# Look up wholesale price per coastal point
coast_ws, coast_ws_src = [], []
for _, r in sample_with_ba.iterrows():
    p, s = get_wholesale_for_ba(r["BA_Abbrev"])
    coast_ws.append(p)
    coast_ws_src.append(s)

sample_with_ba["wholesale_MWh"]    = coast_ws
sample_with_ba["wholesale_source"] = coast_ws_src

print(f"  Coastal points with BA: {sample_with_ba['BA_Abbrev'].notna().sum()}/{len(sample_with_ba)}")

# 9e. Compute LCOE with market-appropriate plant sizing
print("  Computing LCOE with market-appropriate plant sizes...")
coast_lcoes, coast_losses, coast_net_mws, coast_sizes = [], [], [], []
for idx, r in sample_with_ba.iterrows():
    d = r["best_vent_dist_km"]
    if d <= 0 or np.isnan(d):
        coast_lcoes.append(np.nan); coast_losses.append(np.nan)
        coast_net_mws.append(np.nan); coast_sizes.append("")
        continue
    # Determine plant size from BA demand (all coastal points are US)
    demand_mw = get_grid_demand_mw(
        r["BA_Abbrev"], "United States of America", True, ba_demand_map)
    size_label = select_plant_size(demand_mw)
    lcoe, loss, net, gross = compute_lcoe_and_cable_loss(d, size_label)
    coast_lcoes.append(lcoe); coast_losses.append(loss)
    coast_net_mws.append(net); coast_sizes.append(size_label)

sample_with_ba["min_lcoe_MWh"]  = coast_lcoes
sample_with_ba["cable_loss_pct"] = coast_losses
sample_with_ba["plant_size"]     = coast_sizes
sample_with_ba["cost_advantage"] = sample_with_ba["wholesale_MWh"] - sample_with_ba["min_lcoe_MWh"]

print(f"  LCOE range along coast: ${np.nanmin(coast_lcoes):.1f} – ${np.nanmax(coast_lcoes):.1f}/MWh")
coast_size_counts = pd.Series(coast_sizes).value_counts()
print(f"  Coastal plant sizes: {dict(coast_size_counts)}")

# 9e. Save coastal data
sample_with_ba.drop(columns=["index_right"], errors="ignore").to_csv(
    OUTPUT_DIR / "coastal_lcoe_points.csv", index=False)
sample_with_ba.drop(columns=["index_right"], errors="ignore").to_file(
    OUTPUT_DIR / "coastal_lcoe_points.geojson", driver="GeoJSON")
print(f"  Saved coastal data to output/")

###############################################################################
# SECTION 10 — VISUALIZATION: COASTAL LCOE HEATMAP
###############################################################################
print("\n" + "=" * 80)
print("SECTION 10: GENERATING COASTAL LCOE HEATMAP")
print("=" * 80)

# --- 10a. Coastal heatmap figure ---
fig = plt.figure(figsize=(24, 14))
fig.patch.set_facecolor("#0A0E27")

# Main map (CONUS + Pacific)
ax_main = fig.add_axes([0.02, 0.12, 0.62, 0.82])
ax_main.set_facecolor("#0A0E27")

# Hawaii inset
ax_hi = fig.add_axes([0.02, 0.02, 0.18, 0.25])
ax_hi.set_facecolor("#0A0E27")

# Right panel: info
ax_info = fig.add_axes([0.66, 0.05, 0.32, 0.88])
ax_info.set_facecolor("#0A0E27")
ax_info.axis("off")

# Colormap
lcoe_cmap = LinearSegmentedColormap.from_list(
    "lcoe", ["#00F5FF", "#0080FF", "#6B46C1", "#4C1D95"], N=256)

# Cost advantage colormap (green = profitable, red = unprofitable)
adv_cmap = LinearSegmentedColormap.from_list(
    "advantage", ["#EF4444", "#FCD34D", "#22C55E"], N=256)

# Get valid coastal points (cap at 500 $/MWh for visualization — higher = infeasible)
valid_coast = sample_with_ba[
    sample_with_ba["min_lcoe_MWh"].notna() &
    (sample_with_ba["min_lcoe_MWh"] < 500)
].copy()

# Exclude Canadian BAs from BA overlay
non_us_bas = ["AESO", "BCHA", "BCTC", "CFE", "HQT",
              "IESO", "MHEB", "NBSO", "NSPI", "POWX", "SPC"]
us_ba = ba_gdf[~ba_gdf["BA_Abbrev"].isin(non_us_bas)]

for ax, xlim, ylim, title_text in [
    (ax_main, (-132, -64), (23, 52), "CONUS + Pacific NW"),
    (ax_hi,   (-161, -154), (18.5, 22.5), "Hawaii"),
]:
    # Base map
    world.plot(ax=ax, color="#1E293B", edgecolor="#334155", linewidth=0.4)
    us_ba.plot(ax=ax, facecolor="none", edgecolor="#3B82F6", linewidth=0.5, alpha=0.3)

    # Coastal LCOE points
    pts_in_view = valid_coast.cx[xlim[0]:xlim[1], ylim[0]:ylim[1]]
    if len(pts_in_view):
        vmin = valid_coast["min_lcoe_MWh"].quantile(0.02)
        vmax = valid_coast["min_lcoe_MWh"].quantile(0.98)
        sc = ax.scatter(
            pts_in_view.geometry.x, pts_in_view.geometry.y,
            c=pts_in_view["min_lcoe_MWh"], cmap=lcoe_cmap,
            vmin=vmin, vmax=vmax,
            s=18 if ax == ax_main else 35,
            edgecolor="none", alpha=0.9, zorder=4)

    # Vent markers
    us_v = us[us["lcoe_MWh"].notna()]
    vents_in_view = us_v[
        (us_v["longitude"].between(xlim[0], xlim[1])) &
        (us_v["latitude"].between(ylim[0], ylim[1]))
    ]
    if len(vents_in_view):
        ax.scatter(
            vents_in_view["longitude"], vents_in_view["latitude"],
            marker="*", s=250 if ax == ax_main else 180,
            c="#FF6B6B", edgecolor="white", linewidth=1.2, zorder=6)

        # Cable lines from vent to substation
        for _, r in vents_in_view.iterrows():
            if pd.notna(r.get("substation_lat")) and pd.notna(r.get("substation_lon")):
                ax.plot(
                    [r["longitude"], r["substation_lon"]],
                    [r["latitude"], r["substation_lat"]],
                    color="#00F5FF", linewidth=1.2, alpha=0.7,
                    linestyle="--", zorder=5)
                # Substation marker
                ax.scatter(
                    r["substation_lon"], r["substation_lat"],
                    marker="s", s=50 if ax == ax_main else 35,
                    c="#00F5FF", edgecolor="white", linewidth=0.8, zorder=6)

        # Annotations (main map only)
        if ax == ax_main:
            for _, r in vents_in_view.iterrows():
                demand_twh = r["grid_demand_avg_mw"] * 8760 / 1e6 if pd.notna(r.get("grid_demand_avg_mw")) else 0
                lbl = (f"{r['name_id']} [{r.get('plant_size','')}]\n"
                       f"LCOE ${r['lcoe_MWh']:.1f}/MWh | WS ${r['wholesale_MWh']:.1f}\n"
                       f"Sub: {r['nearest_substation'][:20]} ({r['substation_kv']:.0f}kV)\n"
                       f"Cable {r['cable_distance_km']:.0f}km | Loss {r['cable_loss_pct']:.1f}%")
                ax.annotate(lbl, xy=(r["longitude"], r["latitude"]),
                            xytext=(20, 20), textcoords="offset points",
                            fontsize=7, color="#F1F5F9", family="monospace",
                            fontweight="600",
                            bbox=dict(facecolor="#1E293B", alpha=0.95,
                                      edgecolor="#00F5FF", linewidth=1.5,
                                      boxstyle="round,pad=0.4"),
                            arrowprops=dict(arrowstyle="->", color="#00F5FF",
                                            lw=1.2, alpha=0.8),
                            zorder=7)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, color="#1E3A5F", linewidth=0.3, alpha=0.3, linestyle="--")
    ax.tick_params(colors="#94A3B8", labelsize=7 if ax == ax_main else 6)

# Hawaii inset label
ax_hi.set_title("HAWAII", fontsize=9, fontweight="bold", color="#E2E8F0",
                family="monospace", pad=4)

# Main title
ax_main.set_title(
    "US COASTLINE — MINIMUM ACHIEVABLE LCOE FROM OFFSHORE GEOTHERMAL",
    fontsize=15, fontweight="bold", color="#E2E8F0",
    family="monospace", pad=12)

# Colorbar
cbar_ax = fig.add_axes([0.08, 0.06, 0.50, 0.02])
vmin = valid_coast["min_lcoe_MWh"].quantile(0.02)
vmax = valid_coast["min_lcoe_MWh"].quantile(0.98)
sm = plt.cm.ScalarMappable(cmap=lcoe_cmap,
                            norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cb.ax.tick_params(colors="#E2E8F0", labelsize=9)
cb.set_label("Min LCOE at Coast ($/MWh)", color="#E2E8F0", fontsize=11, fontweight="600")

# --- 10b. Right info panel ---
y = 0.97
ax_info.text(0.02, y, "COASTAL LCOE HEATMAP", transform=ax_info.transAxes,
             fontsize=14, fontweight="bold", color="#00F5FF", family="monospace", va="top")
y -= 0.035
ax_info.text(0.02, y, "Min LCOE from real vents | 25km coastal sampling",
             transform=ax_info.transAxes, fontsize=8, color="#94A3B8",
             family="monospace", va="top", style="italic")
y -= 0.04

# Legend items
legend_items = [
    ("★  Red Star", "Hydrothermal Vent (>= 200°C)", "#FF6B6B"),
    ("■  Cyan Square", "Grid Substation (cable landing)", "#00F5FF"),
    ("--  Dashed Line", "Subsea Cable Route", "#00F5FF"),
    ("●  Colored Dot", "Coastal Sample Point (color = LCOE)", "#94A3B8"),
]
for sym, desc, clr in legend_items:
    ax_info.text(0.02, y, f"{sym}: {desc}", transform=ax_info.transAxes,
                 fontsize=8, color=clr, family="monospace", va="top")
    y -= 0.025
y -= 0.015

# Stats
ax_info.plot([0.00, 0.98], [y, y], transform=ax_info.transAxes, color="#334155", linewidth=1)
y -= 0.025

stats = [
    f"Coastal points: {len(valid_coast)}",
    f"LCOE range: ${valid_coast['min_lcoe_MWh'].min():.1f} – ${valid_coast['min_lcoe_MWh'].max():.1f}/MWh",
    f"Median LCOE: ${valid_coast['min_lcoe_MWh'].median():.1f}/MWh",
    f"Best coastal zone: {valid_coast.loc[valid_coast['min_lcoe_MWh'].idxmin(), 'best_vent_name']} region",
]
for s in stats:
    ax_info.text(0.02, y, s, transform=ax_info.transAxes,
                 fontsize=9, color="#E2E8F0", family="monospace", va="top")
    y -= 0.025
y -= 0.015

# US vent table
ax_info.plot([0.00, 0.98], [y, y], transform=ax_info.transAxes, color="#334155", linewidth=1)
y -= 0.025
ax_info.text(0.02, y, "US VENT SITE DETAILS", transform=ax_info.transAxes,
             fontsize=11, fontweight="bold", color="#00F5FF", family="monospace", va="top")
y -= 0.03

td = us[us["lcoe_MWh"].notna()].sort_values("lcoe_MWh")
for _, r in td.iterrows():
    clr = "#22C55E" if (pd.notna(r.get("cost_advantage")) and r["cost_advantage"] > 0) \
          else "#FCD34D" if (pd.notna(r.get("cost_advantage")) and r["cost_advantage"] > -10) \
          else "#FCA5A5"

    demand_twh = r["grid_demand_avg_mw"] * 8760 / 1e6 if pd.notna(r.get("grid_demand_avg_mw")) else 0
    lines = [
        f"{r['name_id']} ({r['maximum_temperature']:.0f}°C) [{r.get('plant_size','')}]",
        f"  Cable: {r['cable_distance_km']:.0f} km → {r['nearest_substation'][:25]} ({r['substation_kv']:.0f}kV)",
        f"  BA: {r['ba_code']} | LCOE: ${r['lcoe_MWh']:.1f} | WS: ${r['wholesale_MWh']:.1f}",
        f"  Advantage: ${r['cost_advantage']:.1f}/MWh | Loss: {r['cable_loss_pct']:.1f}%",
        f"  Market: {demand_twh:.1f} TWh ({r.get('grid_demand_avg_mw', 0):.0f} MW avg)",
    ]
    for line in lines:
        ax_info.text(0.02, y, line, transform=ax_info.transAxes,
                     fontsize=7.5, color=clr, family="monospace", va="top")
        y -= 0.022
    y -= 0.01

# Competitive summary
y -= 0.01
ax_info.plot([0.00, 0.98], [y, y], transform=ax_info.transAxes, color="#334155", linewidth=1)
y -= 0.025
comp = (td["cost_advantage"] > 0).sum() if len(td) else 0
ax_info.text(0.02, y,
             f"Competitive Sites (LCOE < Wholesale): {comp}/{len(td)}",
             transform=ax_info.transAxes, fontsize=10,
             color="#22C55E" if comp > 0 else "#FCA5A5",
             family="monospace", va="top", fontweight="bold")

# Coastal favorability summary
y -= 0.04
ax_info.text(0.02, y, "MOST FAVORABLE COASTAL ZONES:", transform=ax_info.transAxes,
             fontsize=10, fontweight="bold", color="#00F5FF", family="monospace", va="top")
y -= 0.03

# Top 5 cheapest coastal points by BA
top_zones = (valid_coast.groupby("BA_Abbrev")["min_lcoe_MWh"]
             .min().sort_values().head(8))
for ba, lcoe_val in top_zones.items():
    ws_val, _ = get_wholesale_for_ba(ba)
    ws_str = f"${ws_val:.1f}" if pd.notna(ws_val) else "—"
    adv = ws_val - lcoe_val if pd.notna(ws_val) else np.nan
    adv_str = f"${adv:.1f}" if pd.notna(adv) else "—"
    clr = "#22C55E" if (pd.notna(adv) and adv > 0) else "#FCA5A5"
    ax_info.text(0.02, y,
                 f"  {ba:6s}: LCOE ${lcoe_val:.1f} | WS {ws_str} | Adv {adv_str}",
                 transform=ax_info.transAxes, fontsize=8, color=clr,
                 family="monospace", va="top")
    y -= 0.022

heatmap_path = OUTPUT_DIR / "us_coastal_lcoe_heatmap.png"
fig.savefig(heatmap_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"  Saved → {heatmap_path}")

###############################################################################
# SECTION 11 — UPDATED US VENT MAP (with substation routing)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 11: GENERATING US VENT MAP")
print("=" * 80)

fig2 = plt.figure(figsize=(26, 12))
fig2.patch.set_facecolor("#0A0E27")

ax = fig2.add_axes([0.02, 0.05, 0.55, 0.88])
ax3 = fig2.add_axes([0.59, 0.05, 0.39, 0.88])
ax.set_facecolor("#0A0E27")
ax3.set_facecolor("#0A0E27")
ax3.axis("off")

# Plot world + BA boundaries
world.plot(ax=ax, color="#1E293B", edgecolor="#334155", linewidth=0.5)
us_ba.plot(ax=ax, facecolor="none", edgecolor="#3B82F6", linewidth=0.6, alpha=0.4)

us_plot = us[us["lcoe_MWh"].notna()].copy()
if len(us_plot):
    cmap2 = LinearSegmentedColormap.from_list(
        "lcoe", ["#00F5FF", "#0080FF", "#6B46C1", "#4C1D95"], N=100)
    sc2 = ax.scatter(us_plot["longitude"], us_plot["latitude"],
                     c=us_plot["lcoe_MWh"], cmap=cmap2,
                     s=160, edgecolor="white", linewidth=1, zorder=5)
    cb2 = plt.colorbar(sc2, ax=ax, orientation="horizontal",
                       shrink=0.5, pad=0.06, aspect=25)
    cb2.ax.tick_params(colors="#E2E8F0", labelsize=9)
    cb2.set_label("LCOE ($/MWh)", color="#E2E8F0", fontsize=11, fontweight="600")

    for _, r in us_plot.iterrows():
        # Cable line to substation
        if pd.notna(r.get("substation_lat")) and pd.notna(r.get("substation_lon")):
            ax.plot(
                [r["longitude"], r["substation_lon"]],
                [r["latitude"], r["substation_lat"]],
                color="#00F5FF", linewidth=1.5, alpha=0.7,
                linestyle="--", zorder=4)
            ax.scatter(r["substation_lon"], r["substation_lat"],
                       marker="s", s=60, c="#00F5FF",
                       edgecolor="white", linewidth=0.8, zorder=5)

        demand_twh = r["grid_demand_avg_mw"] * 8760 / 1e6 if pd.notna(r.get("grid_demand_avg_mw")) else 0
        lbl = (f"{r['name_id']} [{r.get('plant_size','')}]\n"
               f"LCOE ${r['lcoe_MWh']:.1f}/MWh\n"
               f"Sub: {r['nearest_substation'][:18]} ({r['substation_kv']:.0f}kV)\n"
               f"BA: {r['ba_code']} | WS: ${r['wholesale_MWh']:.1f}\n"
               f"Cable {r['cable_distance_km']:.0f}km | Loss {r['cable_loss_pct']:.1f}%\n"
               f"{r['maximum_temperature']:.0f}°C | Mkt {demand_twh:.1f} TWh")
        ax.annotate(lbl, xy=(r["longitude"], r["latitude"]),
                    xytext=(16, 16), textcoords="offset points",
                    fontsize=7, color="#F1F5F9", family="monospace",
                    fontweight="600",
                    bbox=dict(facecolor="#1E293B", alpha=0.95,
                              edgecolor="#00F5FF", linewidth=1.5,
                              boxstyle="round,pad=0.4"),
                    arrowprops=dict(arrowstyle="->", color="#00F5FF",
                                    lw=1.2, alpha=0.8),
                    zorder=6)

if len(us):
    pad = 8
    ax.set_xlim(us["longitude"].min() - pad, us["longitude"].max() + pad)
    ax.set_ylim(us["latitude"].min() - pad, us["latitude"].max() + pad)

ax.set_title("US — OFFSHORE GEOTHERMAL LCOE (SUBSTATION-ROUTED)",
             fontsize=14, fontweight="bold", color="#E2E8F0",
             family="monospace", pad=12)
ax.grid(True, color="#1E3A5F", linewidth=0.3, alpha=0.3, linestyle="--")
ax.tick_params(colors="#94A3B8", labelsize=8)

# ── Right panel: table ──
td2 = us[us["lcoe_MWh"].notna()].sort_values("lcoe_MWh")
y = 0.97
ax3.text(0.02, y, "US VENT SITE LCOE — SUBSTATION ROUTED", transform=ax3.transAxes,
         fontsize=13, fontweight="bold", color="#00F5FF", family="monospace", va="top")
y -= 0.04
ax3.text(0.02, y, "Cable → nearest ≥69kV coastal substation | BA from substation",
         transform=ax3.transAxes, fontsize=8, color="#94A3B8",
         family="monospace", va="top", style="italic")
y -= 0.035

hdr = ["Site", "Size", "Sub", "BA", "Cable", "LCOE", "WS$", "Adv"]
hx  = [0.00, 0.15, 0.22, 0.44, 0.53, 0.63, 0.76, 0.88]
for x, h in zip(hx, hdr):
    ax3.text(x, y, h, transform=ax3.transAxes, fontsize=8, fontweight="bold",
             color="#94A3B8", family="monospace", va="top")
y -= 0.018
ax3.plot([0.00, 0.98], [y, y], transform=ax3.transAxes, color="#334155", linewidth=1)
y -= 0.015

for _, r in td2.iterrows():
    nm = str(r["name_id"])[:12]
    sz = str(r.get("plant_size", ""))
    sub = str(r.get("nearest_substation", ""))[:16]
    ba = r["ba_code"]
    ds = f"{r['cable_distance_km']:.0f}km"
    lc = f"${r['lcoe_MWh']:.1f}"
    wp = f"${r['wholesale_MWh']:.1f}" if pd.notna(r.get("wholesale_MWh")) else "—"
    ad = f"${r['cost_advantage']:.1f}" if pd.notna(r.get("cost_advantage")) else "—"

    clr = "#22C55E" if (pd.notna(r.get("cost_advantage")) and r["cost_advantage"] > 0) \
          else "#FCD34D" if (pd.notna(r.get("cost_advantage")) and r["cost_advantage"] > -10) \
          else "#FCA5A5"

    for x, v in zip(hx, [nm, sz, sub, ba, ds, lc, wp, ad]):
        ax3.text(x, y, v, transform=ax3.transAxes, fontsize=7.5,
                 color=clr, family="monospace", va="top")
    y -= 0.032

y -= 0.01
ax3.plot([0.00, 0.98], [y, y], transform=ax3.transAxes, color="#334155", linewidth=1)
y -= 0.02

if len(td2):
    ax3.text(0.02, y,
             f"Sites: {len(td2)}  |  "
             f"LCOE: ${td2['lcoe_MWh'].min():.1f}–${td2['lcoe_MWh'].max():.1f}/MWh  |  "
             f"Avg Loss: {td2['cable_loss_pct'].mean():.1f}%",
             transform=ax3.transAxes, fontsize=9, color="#94A3B8",
             family="monospace", va="top", fontweight="bold")

    y -= 0.04
    ax3.text(0.02, y, "SUBSTATION ROUTING DETAILS:",
             transform=ax3.transAxes, fontsize=9, color="#00F5FF",
             family="monospace", va="top", fontweight="bold")
    y -= 0.025
    for _, r in td2.iterrows():
        ax3.text(0.04, y,
                 f"{r['name_id'][:15]} → {r['nearest_substation'][:20]} "
                 f"({r['substation_kv']:.0f}kV, {r['ba_code']})",
                 transform=ax3.transAxes, fontsize=8, color="#E2E8F0",
                 family="monospace", va="top")
        y -= 0.025

    y -= 0.02
    seen_hubs = set()
    ax3.text(0.02, y, "REGIONAL WHOLESALE PRICES (EIA ICE 2025):",
             transform=ax3.transAxes, fontsize=9, color="#00F5FF",
             family="monospace", va="top", fontweight="bold")
    y -= 0.025
    for _, r in td2.iterrows():
        src = r.get("wholesale_source", "")
        if src and src not in seen_hubs:
            seen_hubs.add(src)
            ax3.text(0.04, y,
                     f"{r['ba_code']}: ${r['wholesale_MWh']:.1f}/MWh ({src})",
                     transform=ax3.transAxes, fontsize=8, color="#E2E8F0",
                     family="monospace", va="top")
            y -= 0.025

    comp2 = (td2["cost_advantage"] > 0).sum()
    y -= 0.02
    ax3.text(0.02, y,
             f"Competitive (LCOE < Wholesale): {comp2}/{len(td2)}",
             transform=ax3.transAxes, fontsize=10,
             color="#22C55E" if comp2 > 0 else "#FCA5A5",
             family="monospace", va="top", fontweight="bold")

    y -= 0.04
    ax3.text(0.02, y, f"GRID DEMAND → PLANT SIZING (EIA-861, {BASELOAD_FACTOR * 100:.0f}% baseload):",
             transform=ax3.transAxes, fontsize=9, color="#00F5FF",
             family="monospace", va="top", fontweight="bold")
    y -= 0.025
    for _, r in td2.iterrows():
        dm = r.get("grid_demand_avg_mw")
        if pd.notna(dm):
            ax3.text(0.04, y,
                     f"{r['ba_code']}: {dm * 8760 / 1e6:.1f} TWh baseload ({dm:.0f} MW avg) → {r.get('plant_size', '')}",
                     transform=ax3.transAxes, fontsize=8, color="#E2E8F0",
                     family="monospace", va="top")
            y -= 0.025

vent_map_path = OUTPUT_DIR / "us_lcoe_analysis.png"
fig2.savefig(vent_map_path, dpi=180, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"  Saved → {vent_map_path}")

###############################################################################
# SECTION 12 — WORLD MAP: GLOBAL LCOE + TAM ANALYSIS
###############################################################################
print("\n" + "=" * 80)
print("SECTION 12: GENERATING WORLD MAP WITH TAM ANALYSIS")
print("=" * 80)

# ── 12a. Compute TAM columns ────────────────────────────────────────────────
gdf_vents["annual_gen_mwh"] = gdf_vents["net_power_mw"] * 8760 * _CF
gdf_vents["annual_gen_twh"] = gdf_vents["annual_gen_mwh"] / 1e6
gdf_vents["annual_revenue"] = gdf_vents["annual_gen_mwh"] * gdf_vents["wholesale_MWh"]
gdf_vents["annual_margin"]  = gdf_vents["annual_gen_mwh"] * gdf_vents["cost_advantage"]

OCEAN_GROUP = {
    "N. Pacific": "Pacific", "S. Pacific": "Pacific",
    "N. Atlantic": "Atlantic", "S. Atlantic": "Atlantic",
    "Indian": "Indian", "Arctic": "Arctic/Other",
    "Southern": "Arctic/Other", "Mediterranean": "Mediterranean",
}
gdf_vents["ocean_group"] = gdf_vents["ocean"].map(OCEAN_GROUP).fillna("Other")

# Save world TAM CSV
tam_csv = OUTPUT_DIR / "world_vents_tam.csv"
gdf_vents.drop(columns="geometry").to_csv(tam_csv, index=False)
print(f"  Saved → {tam_csv}")

# Profitable subset
prof = gdf_vents[gdf_vents["cost_advantage"] > 0].copy()
total_cap_gw   = prof["net_power_mw"].sum() / 1000
total_gen_twh  = prof["annual_gen_mwh"].sum() / 1e6
total_rev_b    = prof["annual_revenue"].sum() / 1e9
total_margin_b = prof["annual_margin"].sum() / 1e9
avg_lcoe_prof  = prof["lcoe_MWh"].mean()
avg_ws_prof    = prof["wholesale_MWh"].mean()

print(f"  Profitable vents: {len(prof)}/{len(gdf_vents)}")
print(f"  Total capacity: {total_cap_gw:.1f} GW")
print(f"  Annual revenue: ${total_rev_b:.1f}B | Margin: ${total_margin_b:.1f}B")

# ── 12b. Equirectangular projection (simple lat/lon) ────────────────────────
# Use raw lat/lon for the map — simpler, matches reference style

valid_w = gdf_vents[gdf_vents["lcoe_MWh"].notna()].copy()

# ── 12c. Country-level LCOE heatmap (best LCOE per country) ────────────────
# Use pairs_df to color ALL countries reachable by any vent (not just "best market")
# Each pair already has LCOE computed for the specific cable distance to that country
_valid_pairs = pairs_df[pairs_df["lcoe_MWh"].notna()].copy()
country_best_lcoe = _valid_pairs.groupby("country_name")["lcoe_MWh"].min().to_dict()
# Map to the world GeoDataFrame
world["best_lcoe"] = world["NAME"].map(country_best_lcoe)

# Country vent counts (how many vents can reach each country)
country_vent_counts = _valid_pairs.groupby("country_name")["vent_idx"].nunique().to_dict()
print(f"  Countries with reachable vents: {len(country_best_lcoe)} "
      f"(was {valid_w['nearest_country'].nunique()} with single-country)")

# LCOE color mapping for countries
lcoe_cmap_c = LinearSegmentedColormap.from_list(
    "lcoe_country", ["#22C55E", "#86EFAC", "#FCD34D", "#F97316", "#EF4444"], N=256)

# ── 12d. Select top-30 sites, cluster nearby vents into single labels ──────
_TOP_N = 30
top_sites = valid_w.nsmallest(_TOP_N, "lcoe_MWh").copy()

# Cluster nearby sites so labels don't overlap: merge vents within 5° of each
# other into a single label showing the best vent + count of nearby siblings
_CLUSTER_DEG = 5.0          # merge radius in degrees
clusters = []               # list of dicts describing each label
_used = set()
for idx, r in top_sites.iterrows():
    if idx in _used:
        continue
    # find all top-30 vents within _CLUSTER_DEG of this one
    nearby_mask = (
        (abs(top_sites["latitude"] - r["latitude"]) < _CLUSTER_DEG) &
        (abs(top_sites["longitude"] - r["longitude"]) < _CLUSTER_DEG) &
        (~top_sites.index.isin(_used))
    )
    nearby = top_sites[nearby_mask].sort_values("lcoe_MWh")
    _used.update(nearby.index.tolist())
    best_row = nearby.iloc[0]
    clusters.append({
        **best_row.to_dict(),
        "_n_in_cluster": len(nearby),
        "_cluster_idx": len(clusters),
    })

label_sites = pd.DataFrame(clusters)
print(f"  Top {_TOP_N} sites → {len(label_sites)} labels (clustered)")

# ── 12e. Figure layout — full-width map with annotations ───────────────────
fig3 = plt.figure(figsize=(32, 18))
fig3.patch.set_facecolor("#0A0E27")

ax_map = fig3.add_axes([0.02, 0.05, 0.96, 0.88])
ax_map.set_facecolor("#0A0E27")

# ── 12f. Render world map ───────────────────────────────────────────────────
# Countries without vents: dark slate
world_no_vents = world[world["best_lcoe"].isna()]
world_no_vents.plot(ax=ax_map, color="#141B2D", edgecolor="#1E293B", linewidth=0.3)

# Countries with vents: colored by best LCOE
world_with = world[world["best_lcoe"].notna()].copy()
if len(world_with):
    vmin_lcoe = 35
    vmax_lcoe = 200
    world_with.plot(ax=ax_map, column="best_lcoe", cmap=lcoe_cmap_c,
                    vmin=vmin_lcoe, vmax=vmax_lcoe,
                    edgecolor="#334155", linewidth=0.5)

# Vent markers (all vents as small dots for context)
ax_map.scatter(valid_w["longitude"], valid_w["latitude"],
               s=12, c="#FFFFFF", alpha=0.4, edgecolor="none", zorder=4)

# Highlight labeled sites with larger marker
ax_map.scatter(label_sites["longitude"], label_sites["latitude"],
               s=50, c="#00F5FF", edgecolor="white", linewidth=0.8,
               zorder=6, alpha=0.9)

# Map bounds and styling
ax_map.set_xlim(-185, 185)
ax_map.set_ylim(-72, 78)
ax_map.set_title(
    "GLOBAL HYDROTHERMAL VENT LCOE — OFFSHORE GEOTHERMAL HEATMAP",
    fontsize=18, fontweight="bold", color="#E2E8F0",
    family="monospace", pad=15)
ax_map.set_xticks([])
ax_map.set_yticks([])
for spine in ax_map.spines.values():
    spine.set_color("#334155")

# ── 12g. Annotation callout labels for top-30 sites (clustered) ──────────────
# Offsets keyed by vent name_id (best vent in each cluster).
# Format: name_id → (dx, dy) offset in degrees for the annotation
_OFFSETS = {
    "Calypso Vents":                    ( 15, -10),
    "Guaymas Basin, Southern Trough":   (-28,   8),
    "Grimsey Field":                    (-14,  -8),
    "SPOT, Yonaguni Knoll IV":          ( 12,   5),
    "Pescadero Basin, Auka":            (-35,  -4),
    "Kolumbo":                          (  8,   6),
    "Clark volcano":                    ( 18,   3),
    "Magic Mountain":                   (-28,   8),
    "SPOT, Hatoma Knoll":               ( 18,  -5),
    "EPR, 21 N":                        (-32,  -8),
    "Sasquatch Field":                  (-35,  -4),
    "Yokosuka":                         ( 16,  10),
    "NESCA":                            (-30, -12),
    "Myojin Knoll":                     ( 14,   7),
    "Sea Cliff":                        (-35,   5),
    "SuSu Knolls":                      ( 14,  -6),
    "Brothers volcano":                 ( 20,   8),
    "Loihi Seamount":                   (-22,  -6),
}

for _, r in label_sites.iterrows():
    site_full = str(r["name_id"])
    site = site_full[:28]
    lcoe_val = r["lcoe_MWh"]
    dist_km = r["cable_distance_km"]
    temp_c = r["maximum_temperature"]
    loss_pct = r["cable_loss_pct"]
    psize = str(r.get("plant_size", "—"))
    cn = str(r["nearest_country"])
    n_cluster = int(r["_n_in_cluster"])

    # Color based on LCOE
    if lcoe_val < 45:
        box_color = "#22C55E"  # green
        text_color = "#22C55E"
    elif lcoe_val < 80:
        box_color = "#86EFAC"  # light green
        text_color = "#86EFAC"
    elif lcoe_val < 150:
        box_color = "#FCD34D"  # amber
        text_color = "#FCD34D"
    else:
        box_color = "#EF4444"  # red
        text_color = "#EF4444"

    # Build label text — show cluster count if > 1 vent merged
    cluster_note = f"  (+{n_cluster - 1} nearby)" if n_cluster > 1 else ""
    label_lines = (
        f"{site}{cluster_note}\n"
        f"LCOE: ${lcoe_val:.1f}/MWh  |  {psize}\n"
        f"Dist: {dist_km:.0f} km  |  {temp_c:.0f}°C\n"
        f"Cable Loss: {loss_pct:.1f}%"
    )

    # Get offset — try vent name first, then country, then default
    dx, dy = _OFFSETS.get(site_full, _OFFSETS.get(cn, (15, 5)))
    vent_x = r["longitude"]
    vent_y = r["latitude"]

    ax_map.annotate(
        label_lines,
        xy=(vent_x, vent_y),
        xytext=(vent_x + dx, vent_y + dy),
        fontsize=6.0, color=text_color, family="monospace",
        fontweight="bold",
        va="center", ha="left" if dx > 0 else "right",
        bbox=dict(facecolor="#0A0E27", alpha=0.93,
                  edgecolor=box_color, linewidth=1.2,
                  boxstyle="round,pad=0.35"),
        arrowprops=dict(arrowstyle="->", color=box_color,
                        lw=1.0, connectionstyle="arc3,rad=0.12"),
        zorder=10)

# ── 12h. Colorbar ───────────────────────────────────────────────────────────
ax_cbar = fig3.add_axes([0.30, 0.02, 0.40, 0.015])
sm_c = plt.cm.ScalarMappable(cmap=lcoe_cmap_c,
                              norm=plt.Normalize(vmin=vmin_lcoe, vmax=vmax_lcoe))
sm_c.set_array([])
cb_c = fig3.colorbar(sm_c, cax=ax_cbar, orientation="horizontal")
cb_c.ax.tick_params(colors="#E2E8F0", labelsize=9)
cb_c.set_label("Best LCOE by Country ($/MWh)", color="#E2E8F0",
               fontsize=11, fontweight="600", family="monospace")

# ── 12i. Summary text (top-right corner) ────────────────────────────────────
summary = (f"{len(valid_w)} vents analysed  |  "
           f"{len(prof)} profitable  |  "
           f"{total_cap_gw:.0f} GW capacity  |  "
           f"${total_rev_b:.0f}B/yr revenue")
ax_map.text(0.99, 0.01, summary, transform=ax_map.transAxes,
            fontsize=8, color="#94A3B8", family="monospace",
            ha="right", va="bottom",
            bbox=dict(facecolor="#0A0E27", alpha=0.8,
                      edgecolor="#334155", linewidth=0.5,
                      boxstyle="round,pad=0.3"))

# ── 12j. Save ────────────────────────────────────────────────────────────────
world_map_path = OUTPUT_DIR / "world_lcoe_tam_analysis.png"
fig3.savefig(world_map_path, dpi=180, bbox_inches="tight",
             facecolor=fig3.get_facecolor())
plt.close()
print(f"  Saved → {world_map_path}")

###############################################################################
# DONE
###############################################################################
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print(f"  Outputs in: {OUTPUT_DIR}")
print(f"    - vents_with_lcoe_v3.csv (all 126 vents, market-sized)")
print(f"    - us_vents_lcoe.csv (US subset)")
print(f"    - coastal_lcoe_points.csv / .geojson (8K+ coastal points)")
print(f"    - us_coastal_lcoe_heatmap.png")
print(f"    - us_lcoe_analysis.png")
print(f"    - world_lcoe_tam_analysis.png (world map + TAM)")
print(f"    - world_vents_tam.csv (all vents + TAM columns)")
print(f"\n  Plant sizes used:")
for sz in ["2MW", "10MW", "50MW", "250MW", "1GW"]:
    cnt = (gdf_vents["plant_size"] == sz).sum()
    if cnt > 0:
        net = PLANT_SIZES[sz]["net_mw"]
        print(f"    {sz} ({net} MW net): {cnt} vents")
