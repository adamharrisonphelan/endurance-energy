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
from shapely.ops import transform as shapely_transform, nearest_points
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_hex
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
MAX_CABLE_DISTANCE_KM = 750    # Max cable distance for candidate countries (based on longest operational HVDC submarine cable ~720 km)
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

import math

def _haversine_single(lat1, lon1, lat2, lon2):
    """Haversine distance between two points in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2)**2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2)**2)
    return R * 2 * math.asin(math.sqrt(a))

def assign_regional_zone(country_upper, landing_lat, landing_lon):
    """Assign a regional pricing zone for multi-zone countries.
    Uses nearest-anchor-point logic: the cable landing point is assigned
    to whichever zone's coastal anchor is geographically closest.
    Returns (zone_code, zone_dict) or (None, None) if no zones defined.
    """
    zones = REGIONAL_ZONES.get(country_upper)
    if not zones:
        return None, None
    best_zone, best_dist = None, float('inf')
    for z in zones:
        d = _haversine_single(landing_lat, landing_lon,
                              z["anchor_lat"], z["anchor_lon"])
        if d < best_dist:
            best_dist = d
            best_zone = z
    return best_zone["code"], best_zone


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


def get_grid_demand_mw(ba_code, country_name, is_us,
                       ba_demand_map_ref=None, zone_code=None):
    """Return average baseload demand in MW for plant sizing.
    US: uses BA-level EIA-861 baseload demand.
    Non-US with zone: uses zone-level consumption from REGIONAL_ZONES.
    Non-US without zone: uses country-level total consumption × baseload factor.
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
    # Non-US: check regional zone consumption first
    cn_upper = str(country_name).upper()
    if zone_code and cn_upper in REGIONAL_ZONES:
        zone_dict = next(
            (z for z in REGIONAL_ZONES[cn_upper] if z["code"] == zone_code), None)
        if zone_dict and zone_dict.get("consumption_twh"):
            twh = zone_dict["consumption_twh"]
            return twh * 1e6 / 8760 * BASELOAD_FACTOR
    # Country-level fallback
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

# 2e. EMBER European wholesale electricity prices (direct market data)
# Source: ENTSO-E day-ahead auction prices, CC-BY-4.0
# This is the highest-quality wholesale data — actual exchange-cleared prices.
_ember_path = DATA_DIR / "ember_eu_wholesale_monthly.csv"
if _ember_path.exists():
    _ember_raw = pd.read_csv(_ember_path)
    _ember_raw["Date"] = pd.to_datetime(_ember_raw["Date"])
    # Use most recent full year of data
    _latest_yr = _ember_raw["Date"].dt.year.max()
    if _ember_raw[_ember_raw["Date"].dt.year == _latest_yr]["Date"].dt.month.nunique() < 6:
        _latest_yr -= 1   # not enough months — fall back to prior year
    _ember_yr = _ember_raw[_ember_raw["Date"].dt.year == _latest_yr]
    EUR_USD = 1.08     # approximate 2024 average EUR/USD rate
    ember_ws = (_ember_yr.groupby("Country")["Price (EUR/MWhe)"]
                .mean().mul(EUR_USD).to_frame("wholesale_usd_mwh"))
    ember_ws["cn"] = ember_ws.index.str.upper()
    # Fix name mismatches vs Natural Earth
    _ember_name_map = {
        "CZECHIA": "CZECH REPUBLIC",
        "UNITED KINGDOM": "UNITED KINGDOM",
    }
    ember_ws["cn"] = ember_ws["cn"].replace(_ember_name_map)
    ember_ws = ember_ws.set_index("cn")
    print(f"  EMBER: {len(ember_ws)} European countries with {_latest_yr} wholesale data")
else:
    ember_ws = pd.DataFrame(columns=["wholesale_usd_mwh"])
    ember_ws.index.name = "cn"
    print("  EMBER: data file not found — skipping")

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

# ── Direct wholesale prices from market research ────────────────────────────
# These bypass the retail × ratio estimation entirely.
# Priority: EMBER (European) > DIRECT_WHOLESALE > google_ws > globpetro×ratio
# Sources: JEPX, KEPCO SMP, AEMO NEM, IEA, WESM, CENACE, CCEE, XM, COES, AESO
# All prices updated to 2025 where credible data is available.
DIRECT_WHOLESALE = {
    # ── Asia-Pacific ──
    "JAPAN":                ( 82.0,   "JEPX FY2025 avg ¥12.2/kWh (Shulman Advisory)"),
    "SOUTH KOREA":          ( 83.0,   "KEPCO SMP Q3 2025 KRW118/kWh"),
    "TAIWAN":               ( 91.0,   "Taipower avg generation cost 2025 ~NT$2.8/kWh"),
    "AUSTRALIA":            ( 58.0,   "AEMO NEM 2025 avg AUD$90 (quarterly reports)"),
    "NEW ZEALAND":          ( 85.0,   "NZ EA 2025 — highly volatile, est ~NZD$140 avg"),
    "CHINA":                ( 60.0,   "on-grid benchmark 2025 ~CNY 0.43/kWh (Carbon Brief)"),
    "INDIA":                ( 45.0,   "IEX 2025 avg — H1 $51, Q4 ~$36 (IEA Mid-Year)"),
    "INDONESIA":            ( 78.0,   "PLN BPP 2025 ~IDR 1200/kWh (IEEFA/ESDM)"),
    "PHILIPPINES":          ( 75.0,   "WESM Jan-Nov 2025 avg PHP4320/MWh (IEMOP)"),
    # ── Americas ──
    "MEXICO":               ( 55.0,   "CENACE MDA — no 2025 annual avg yet, est stable"),
    "BRAZIL":               ( 40.0,   "CCEE PLD 2025 — volatile, ~BRL165 avg (CEIC)"),
    "CHILE":                ( 95.0,   "CMg May 2025 ~CLP90.7/kWh industrial (Intratec)"),
    "COLOMBIA":             ( 34.0,   "XM Jul 2025 avg COP138/kWh (xm.com.co)"),
    "PERU":                 ( 30.0,   "COES Q1 2025 avg $29.5/MWh (coes.org.pe)"),
    "CANADA":               ( 30.0,   "AESO 2025 ~CAD40/MWh, IESO ~CAD53 (Alberta MSA)"),
    "ICELAND":              ( 25.0,   "Landsvirkjun — no public 2025 data, hydro/geothermal"),
    # ── Middle East / Africa / Europe ──
    "SAUDI ARABIA":         ( 20.0,   "SEC regulated tariff, heavily subsidized"),
    "RUSSIA":               ( 23.0,   "ETS zone 1 Oct 2025 RUB2120/MWh (Interfax)"),
    # ── Smaller / no-market countries (retail-derived, less volatile) ──
    "LIBERIA":              (212.0,   "World Bank retail×0.45"),
    "CÔTE D'IVOIRE":        ( 55.0,   "IEA/WB ~$120 retail × 0.45"),
    "GUINEA":               ( 72.0,   "WB ~$160 retail × 0.45"),
    "GUYANA":               ( 85.0,   "GPL tariff ~$190 × 0.45"),
    "NORTH MACEDONIA":      ( 85.0,   "Balkan regional ~€80/MWh"),
    "KOSOVO":               ( 90.0,   "ALPEX ~€90/MWh"),
    "MONTENEGRO":           ( 85.0,   "Balkan regional ~€80/MWh"),
    "PALESTINE":            ( 70.0,   "IEC tariff-based"),
    "N. CYPRUS":            (100.0,   "Turkey-connected, diesel backup"),
    "NORTH KOREA":          ( 50.0,   "minimal market, state-set"),
    "PUERTO RICO":          ( 90.0,   "LUMA ~$200 retail × 0.45"),
    "SOLOMON IS.":          (250.0,   "diesel island, high cost"),
    "SOLOMON ISLANDS":      (250.0,   "diesel island, high cost"),
    "NEW CALEDONIA":        (120.0,   "French territory, diesel/nickel"),
    # Antarctica: no commercial electricity market — intentionally stays NaN
}
# Backwards-compat alias
MANUAL_WHOLESALE = DIRECT_WHOLESALE

###############################################################################
# REGIONAL WHOLESALE ZONES — multi-zone countries with 2025 sub-national prices
# Each zone: code, name, anchor_lat/lon (coastal reference for nearest-zone
# assignment), wholesale_usd_mwh, source, consumption_twh (for plant sizing).
###############################################################################
REGIONAL_ZONES = {
    # ── Australia (AEMO NEM 2025 quarterly reports, annual avg) ──
    "AUSTRALIA": [
        {"code": "AU-NSW", "name": "New South Wales (NEM)",
         "anchor_lat": -33.86, "anchor_lon": 151.21,
         "wholesale_usd_mwh": 68.0, "source": "AEMO NEM NSW 2025 AUD$106",
         "consumption_twh": 72.0},
        {"code": "AU-VIC", "name": "Victoria (NEM)",
         "anchor_lat": -38.25, "anchor_lon": 144.96,
         "wholesale_usd_mwh": 52.0, "source": "AEMO NEM VIC 2025 AUD$80",
         "consumption_twh": 45.0},
        {"code": "AU-QLD", "name": "Queensland (NEM)",
         "anchor_lat": -27.47, "anchor_lon": 153.03,
         "wholesale_usd_mwh": 56.0, "source": "AEMO NEM QLD 2025 AUD$87",
         "consumption_twh": 55.0},
        {"code": "AU-SA",  "name": "South Australia (NEM)",
         "anchor_lat": -34.93, "anchor_lon": 138.60,
         "wholesale_usd_mwh": 59.0, "source": "AEMO NEM SA 2025 AUD$92",
         "consumption_twh": 12.0},
        {"code": "AU-TAS", "name": "Tasmania (NEM)",
         "anchor_lat": -42.88, "anchor_lon": 147.33,
         "wholesale_usd_mwh": 63.0, "source": "AEMO NEM TAS 2025 AUD$97",
         "consumption_twh": 10.0},
        {"code": "AU-WA",  "name": "Western Australia (SWIS)",
         "anchor_lat": -31.95, "anchor_lon": 115.86,
         "wholesale_usd_mwh": 66.0, "source": "AEMO WEM 2025 AUD$102",
         "consumption_twh": 35.0},
    ],
    # ── Japan (JEPX area prices, Jan 2026 monthly avg as proxy for FY2025) ──
    "JAPAN": [
        {"code": "JP-HKD", "name": "Hokkaido",
         "anchor_lat": 42.33, "anchor_lon": 141.00,
         "wholesale_usd_mwh": 91.0, "source": "JEPX Hokkaido ¥13.63/kWh",
         "consumption_twh": 32.0},
        {"code": "JP-THK", "name": "Tohoku",
         "anchor_lat": 38.27, "anchor_lon": 140.87,
         "wholesale_usd_mwh": 79.0, "source": "JEPX Tohoku ¥11.84/kWh",
         "consumption_twh": 72.0},
        {"code": "JP-TKY", "name": "Tokyo",
         "anchor_lat": 35.45, "anchor_lon": 139.64,
         "wholesale_usd_mwh": 80.0, "source": "JEPX Tokyo ¥12.07/kWh",
         "consumption_twh": 280.0},
        {"code": "JP-CHB", "name": "Chubu",
         "anchor_lat": 34.97, "anchor_lon": 136.91,
         "wholesale_usd_mwh": 78.0, "source": "JEPX Chubu ¥11.67/kWh",
         "consumption_twh": 130.0},
        {"code": "JP-HRK", "name": "Hokuriku",
         "anchor_lat": 36.59, "anchor_lon": 136.63,
         "wholesale_usd_mwh": 72.0, "source": "JEPX Hokuriku ¥10.79/kWh",
         "consumption_twh": 28.0},
        {"code": "JP-KNS", "name": "Kansai",
         "anchor_lat": 34.69, "anchor_lon": 135.20,
         "wholesale_usd_mwh": 70.0, "source": "JEPX Kansai ¥10.49/kWh",
         "consumption_twh": 140.0},
        {"code": "JP-CGK", "name": "Chugoku",
         "anchor_lat": 34.40, "anchor_lon": 132.46,
         "wholesale_usd_mwh": 70.0, "source": "JEPX Chugoku ¥10.47/kWh",
         "consumption_twh": 55.0},
        {"code": "JP-SKK", "name": "Shikoku",
         "anchor_lat": 33.84, "anchor_lon": 132.77,
         "wholesale_usd_mwh": 59.0, "source": "JEPX Shikoku ¥8.91/kWh",
         "consumption_twh": 27.0},
        {"code": "JP-KYU", "name": "Kyushu",
         "anchor_lat": 33.59, "anchor_lon": 130.40,
         "wholesale_usd_mwh": 69.0, "source": "JEPX Kyushu ¥10.33/kWh",
         "consumption_twh": 85.0},
        {"code": "JP-OKN", "name": "Okinawa",
         "anchor_lat": 26.33, "anchor_lon": 127.80,
         "wholesale_usd_mwh": 120.0, "source": "OEPC regulated (isolated island)",
         "consumption_twh": 7.5},
    ],
    # ── China (NDRC benchmarks + provincial spot markets, 2025 on-grid) ──
    "CHINA": [
        {"code": "CN-NE",  "name": "Northeast Grid",
         "anchor_lat": 38.92, "anchor_lon": 121.64,
         "wholesale_usd_mwh": 51.0, "source": "NDRC NE ~CNY0.37/kWh",
         "consumption_twh": 510.0},
        {"code": "CN-N",   "name": "North Grid",
         "anchor_lat": 39.08, "anchor_lon": 117.72,
         "wholesale_usd_mwh": 56.0, "source": "NDRC North ~CNY0.40/kWh",
         "consumption_twh": 1520.0},
        {"code": "CN-E",   "name": "East Grid",
         "anchor_lat": 31.23, "anchor_lon": 121.47,
         "wholesale_usd_mwh": 60.0, "source": "NDRC East ~CNY0.43/kWh",
         "consumption_twh": 2200.0},
        {"code": "CN-C",   "name": "Central Grid",
         "anchor_lat": 30.57, "anchor_lon": 114.30,
         "wholesale_usd_mwh": 53.0, "source": "NDRC Central ~CNY0.38/kWh",
         "consumption_twh": 1100.0},
        {"code": "CN-S",   "name": "South Grid",
         "anchor_lat": 23.12, "anchor_lon": 113.26,
         "wholesale_usd_mwh": 56.0, "source": "Guangdong spot 2025 ~CNY0.40",
         "consumption_twh": 1450.0},
        {"code": "CN-NW",  "name": "Northwest Grid",
         "anchor_lat": 36.06, "anchor_lon": 103.83,
         "wholesale_usd_mwh": 42.0, "source": "NDRC NW ~CNY0.30/kWh",
         "consumption_twh": 850.0},
    ],
    # ── Canada (AESO, IESO, HQ, BC Hydro, 2025) ──
    "CANADA": [
        {"code": "CA-BC",  "name": "British Columbia",
         "anchor_lat": 49.29, "anchor_lon": -123.12,
         "wholesale_usd_mwh": 28.0, "source": "BC Hydro ~CAD38/MWh",
         "consumption_twh": 60.0},
        {"code": "CA-AB",  "name": "Alberta",
         "anchor_lat": 51.05, "anchor_lon": -114.07,
         "wholesale_usd_mwh": 33.0, "source": "AESO pool 2025 ~CAD45/MWh",
         "consumption_twh": 85.0},
        {"code": "CA-ON",  "name": "Ontario",
         "anchor_lat": 43.65, "anchor_lon": -79.38,
         "wholesale_usd_mwh": 25.0, "source": "IESO OEMP 2025 ~CAD35/MWh",
         "consumption_twh": 140.0},
        {"code": "CA-QC",  "name": "Quebec",
         "anchor_lat": 46.81, "anchor_lon": -71.22,
         "wholesale_usd_mwh": 29.0, "source": "HQ heritage pool ~CAD40/MWh",
         "consumption_twh": 185.0},
        {"code": "CA-MT",  "name": "Maritimes",
         "anchor_lat": 44.65, "anchor_lon": -63.57,
         "wholesale_usd_mwh": 49.0, "source": "NB Power/NSPI ~CAD68/MWh",
         "consumption_twh": 30.0},
    ],
    # ── Brazil (CCEE PLD submarkets, 2025 est) ──
    "BRAZIL": [
        {"code": "BR-SE",  "name": "Southeast/Center-West",
         "anchor_lat": -22.91, "anchor_lon": -43.17,
         "wholesale_usd_mwh": 28.0, "source": "CCEE PLD SE/CO 2025",
         "consumption_twh": 340.0},
        {"code": "BR-S",   "name": "South",
         "anchor_lat": -27.59, "anchor_lon": -48.55,
         "wholesale_usd_mwh": 28.0, "source": "CCEE PLD S 2025",
         "consumption_twh": 100.0},
        {"code": "BR-NE",  "name": "Northeast",
         "anchor_lat": -8.05,  "anchor_lon": -34.87,
         "wholesale_usd_mwh": 23.0, "source": "CCEE PLD NE 2025 (wind surplus)",
         "consumption_twh": 95.0},
        {"code": "BR-N",   "name": "North",
         "anchor_lat": -1.46,  "anchor_lon": -48.50,
         "wholesale_usd_mwh": 27.0, "source": "CCEE PLD N 2025",
         "consumption_twh": 45.0},
    ],
    # ── Russia (ETS wholesale zones, 2025) ──
    "RUSSIA": [
        {"code": "RU-EU",  "name": "European/Urals Zone",
         "anchor_lat": 59.93, "anchor_lon": 30.32,
         "wholesale_usd_mwh": 23.0, "source": "ETS zone 1 2025 ~RUB2100/MWh",
         "consumption_twh": 720.0},
        {"code": "RU-SIB", "name": "Siberia Zone",
         "anchor_lat": 56.50, "anchor_lon": 85.00,
         "wholesale_usd_mwh": 17.0, "source": "ETS zone 2 2025 ~RUB1600/MWh",
         "consumption_twh": 280.0},
    ],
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
            # Compute cable landing point on this country's coastline
            _, landing_pt = nearest_points(pt, c_geom)
            vent_country_rows.append({
                "vent_idx": vent_idx,
                "vent_i": i,
                "country_name": c_row["NAME"],
                "country_iso3": c_row["ISO_A3"] if "ISO_A3" in ws_world.columns else "",
                "shore_distance_km": d_km_val,
                "landing_lat": landing_pt.y,
                "landing_lon": landing_pt.x,
            })
            found_any = True

    # Fallback: if no country within range, keep nearest one
    if not found_any:
        d = ws_world.geometry.distance(pt)
        mi = d.idxmin()
        _, landing_pt = nearest_points(pt, ws_world.loc[mi, "geometry"])
        vent_country_rows.append({
            "vent_idx": vent_idx,
            "vent_i": i,
            "country_name": ws_world.loc[mi, "NAME"],
            "country_iso3": ws_world.loc[mi, "ISO_A3"] if "ISO_A3" in ws_world.columns else "",
            "shore_distance_km": dist_km(pt, ws_world.loc[mi, "geometry"]),
            "landing_lat": landing_pt.y,
            "landing_lon": landing_pt.x,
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

# ── 4c. Regional zone assignment for multi-zone countries ──────────────────
print("  Assigning regional zones for multi-zone countries...")
zone_codes_p, zone_names_p = [], []
for _, pair in pairs_df.iterrows():
    cn = str(pair["country_name"]).upper()
    if cn in REGIONAL_ZONES and pd.notna(pair.get("landing_lat")):
        zcode, zdict = assign_regional_zone(
            cn, pair["landing_lat"], pair["landing_lon"])
        zone_codes_p.append(zcode)
        zone_names_p.append(zdict["name"] if zdict else "")
    else:
        zone_codes_p.append(None)
        zone_names_p.append("")

pairs_df["zone_code"] = zone_codes_p
pairs_df["zone_name"] = zone_names_p

_zone_counts = pairs_df[pairs_df["zone_code"].notna()]["zone_code"].value_counts()
if len(_zone_counts):
    print(f"  Zone assignments ({len(_zone_counts)} zones across "
          f"{pairs_df[pairs_df['zone_code'].notna()]['country_name'].str.upper().nunique()} countries):")
    for zc, cnt in _zone_counts.head(15).items():
        print(f"    {zc:10s}  {cnt:3d} pairs")
    if len(_zone_counts) > 15:
        print(f"    ... and {len(_zone_counts) - 15} more zones")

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

# Wholesale price resolution waterfall (highest quality first):
#   1. EMBER — actual European exchange day-ahead prices (31 countries)
#   2. REGIONAL_ZONES — sub-national zone prices (AU, JP, CN, CA, BR, RU)
#   3. DIRECT_WHOLESALE — researched national market prices
#   4. US BA — ICE hub / EIA-861 prices (US Balancing Authorities)
#   5. google_ws — WholesaleEstimates.csv (grid-class ratios, 112 countries)
#   6. globpetro×ratio — GlobalPetro retail × grid-class-specific ratio (fallback)
ws_prices_p, ws_sources_p = [], []
_src_counts = {}

for _, pair in pairs_df.iterrows():
    country = pair["country_name"]
    cn = str(country).upper()
    p, s = np.nan, None

    # Tier 1: EMBER direct wholesale (European exchange data)
    if cn in ember_ws.index:
        p = ember_ws.loc[cn, "wholesale_usd_mwh"]
        s = "ember"
    # Tier 2: Regional zone pricing (multi-zone countries)
    elif cn in REGIONAL_ZONES and pair.get("zone_code"):
        zone_dict = next(
            (z for z in REGIONAL_ZONES[cn] if z["code"] == pair["zone_code"]),
            None)
        if zone_dict:
            p = zone_dict["wholesale_usd_mwh"]
            s = f"regional ({zone_dict['source']})"
        elif cn in DIRECT_WHOLESALE:
            p, s = DIRECT_WHOLESALE[cn]
            s = f"direct ({s})"
    # Tier 3: DIRECT_WHOLESALE (flat national for non-zoned countries)
    elif cn in DIRECT_WHOLESALE:
        p, s = DIRECT_WHOLESALE[cn]
        s = f"direct ({s})"
    # Tier 4: US BA-level pricing
    elif "United States" in str(country):
        p, s = get_wholesale_for_ba(pair["ba_code"])
    # Tier 5: google_ws (WholesaleEstimates.csv)
    else:
        row = google_ws[google_ws["cn"] == cn]
        if len(row) and pd.notna(row.iloc[0]["WholesalePrice_MWh"]):
            p, s = row.iloc[0]["WholesalePrice_MWh"], "google_ws"
        else:
            # Tier 6: globpetro retail × grid-class ratio
            gp = globpetro[globpetro["cn"] == cn]
            if len(gp) and pd.notna(gp.iloc[0]["Avg_MWh"]):
                ratio = COUNTRY_WS_RATIO.get(cn, 0.45)
                p = gp.iloc[0]["Avg_MWh"] * ratio
                s = f"globpetro×{ratio:.2f}"

    ws_prices_p.append(p)
    ws_sources_p.append(s)
    # Track source counts
    src_key = s.split("(")[0].strip() if s else "NaN"
    _src_counts[src_key] = _src_counts.get(src_key, 0) + 1

# Print source breakdown
print("  Wholesale source breakdown (pairs):")
for src, cnt in sorted(_src_counts.items(), key=lambda x: -x[1]):
    print(f"    {src:25s}  {cnt:4d} pairs")

pairs_df["wholesale_MWh"]    = ws_prices_p
pairs_df["wholesale_source"] = ws_sources_p

###############################################################################
# SECTION 6 — COMPUTE LCOE (per vent-country pair, market-adaptive sizing)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 6: COMPUTING LCOE (MULTI-COUNTRY, MARKET-ADAPTIVE SIZING)")
print("=" * 80)

# Build BA demand maps for US sizing and TAM
ba_demand_map = demand_by_ba.set_index("BA Code")["baseload_demand_mwh"].to_dict()
ba_total_demand_map = demand_by_ba.set_index("BA Code")["total_demand_mwh"].to_dict()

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
        pair["ba_code"], pair["country_name"], is_us,
        ba_demand_map, pair.get("zone_code"))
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
gdf_vents["zone_code"]          = gdf_vents.index.map(best_map["zone_code"])
gdf_vents["zone_name"]          = gdf_vents.index.map(best_map["zone_name"])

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

# ── Display toggles (set to True to enable) ───────────────────────────────
SHOW_COUNTRY_TAM_LABELS  = False   # top-10 country revenue/capacity labels
SHOW_US_SATURATION_BOX   = False   # orange US grid saturation callout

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

# Vent-level supply stats (NOT demand-capped — used for vent-level diagnostics only)
prof = gdf_vents[gdf_vents["cost_advantage"] > 0].copy()
total_cap_gw   = prof["net_power_mw"].sum() / 1000
total_gen_twh  = prof["annual_gen_mwh"].sum() / 1e6
avg_lcoe_prof  = prof["lcoe_MWh"].mean()
avg_ws_prof    = prof["wholesale_MWh"].mean()

print(f"  Profitable vents: {len(prof)}/{len(gdf_vents)}")
print(f"  Vent supply capacity: {total_cap_gw:.1f} GW (uncapped)")

# ── 12a2. Consumption-based Country TAM ──────────────────────────────────────
# TAM = grid consumption of each market where at least one vent can undercut
# the local wholesale price.  A market's TAM is its own demand — more vents
# nearby do NOT increase it (no double-counting).
print("\n  Computing consumption-based country TAM...")

# Filter pairs_df to profitable pairs (LCOE < wholesale)
_tam_pairs = pairs_df[pairs_df["cost_advantage"] > 0].copy()

# Assign a market key to each pair
def _assign_market_key(row):
    cn = str(row["country_name"])
    cn_upper = cn.upper()
    is_us = "United States" in cn
    zc = row.get("zone_code")
    ba = row.get("ba_code", "")
    if is_us and ba:
        return f"US:{ba}"
    elif pd.notna(zc) and cn_upper in REGIONAL_ZONES:
        return f"{cn}:{zc}"
    else:
        return cn

_tam_pairs["market_key"] = _tam_pairs.apply(_assign_market_key, axis=1)

# Group by market_key → one row per addressable market
market_agg = _tam_pairs.groupby("market_key").agg(
    country_name=("country_name", "first"),
    zone_code=("zone_code", "first"),
    ba_code=("ba_code", "first"),
    wholesale_MWh=("wholesale_MWh", "first"),
    best_lcoe_MWh=("lcoe_MWh", "min"),
    n_vents_serving=("vent_idx", "nunique"),
).reset_index()

# Look up baseload demand (TWh) for each market unit
# US: EIA-861 baseload_demand_mwh (total × BASELOAD_FACTOR, already computed)
# Others: consumption_twh × BASELOAD_FACTOR
def _lookup_baseload_twh(row):
    cn_upper = str(row["country_name"]).upper()
    is_us = "United States" in str(row["country_name"])
    ba = row.get("ba_code", "")
    zc = row.get("zone_code")
    # US: BA-level baseload demand (already has BASELOAD_FACTOR applied)
    if is_us and ba:
        bl_mwh = ba_demand_map.get(ba)
        if bl_mwh is None:
            alias = ba_code_aliases.get(ba)
            if alias:
                bl_mwh = ba_demand_map.get(alias)
        if bl_mwh is not None and not np.isnan(bl_mwh):
            return bl_mwh / 1e6  # MWh → TWh
    # Zoned countries: zone-level consumption × BASELOAD_FACTOR
    if pd.notna(zc) and cn_upper in REGIONAL_ZONES:
        zone_dict = next(
            (z for z in REGIONAL_ZONES[cn_upper] if z["code"] == zc), None)
        if zone_dict and zone_dict.get("consumption_twh"):
            return zone_dict["consumption_twh"] * BASELOAD_FACTOR
    # Country-level fallback × BASELOAD_FACTOR
    twh = COUNTRY_CONSUMPTION_TWH.get(cn_upper, 0)
    return twh * BASELOAD_FACTOR if twh and twh > 0 else 0

market_agg["baseload_twh"] = market_agg.apply(_lookup_baseload_twh, axis=1)

# Filter out markets with no consumption data
market_agg = market_agg[market_agg["baseload_twh"] > 0].copy()

# Compute demand and revenue using baseload demand
market_agg["demand_avg_gw"]    = market_agg["baseload_twh"] * 1e6 / 8760 / 1000
market_agg["cost_advantage"]   = market_agg["wholesale_MWh"] - market_agg["best_lcoe_MWh"]
market_agg["annual_revenue_b"] = (market_agg["baseload_twh"] * 1e6 * _CF
                                  * market_agg["wholesale_MWh"] / 1e9)
market_agg["annual_margin_b"]  = (market_agg["baseload_twh"] * 1e6 * _CF
                                  * market_agg["cost_advantage"] / 1e9)

country_tam = market_agg.sort_values("annual_revenue_b", ascending=False).reset_index(drop=True)

# Totals
tam_total_gw       = country_tam["demand_avg_gw"].sum()
tam_total_rev_b    = country_tam["annual_revenue_b"].sum()
tam_total_margin_b = country_tam["annual_margin_b"].sum()

# Print market-level TAM
print(f"\n  Country TAM — consumption-based (top 15 by revenue):")
print(f"  {'Market':<35s}  {'Vents':>5s}  {'Demand':>8s}  {'WS':>6s}  "
      f"{'LCOE':>6s}  {'Rev':>8s}  {'Margin':>8s}")
print(f"  {'-'*35}  {'-'*5}  {'-'*8}  {'-'*6}  {'-'*6}  {'-'*8}  {'-'*8}")
for _, r in country_tam.head(15).iterrows():
    label = r["market_key"]
    if len(label) > 35:
        label = label[:32] + "..."
    print(f"  {label:<35s}  {int(r.n_vents_serving):>5d}  "
          f"{r.demand_avg_gw:>6.1f}GW  ${r.wholesale_MWh:>4.0f}  "
          f"${r.best_lcoe_MWh:>4.0f}  ${r.annual_revenue_b:>6.1f}B  "
          f"${r.annual_margin_b:>6.1f}B")

print(f"\n  Total addressable market: {tam_total_gw:.0f} GW demand  |  "
      f"${tam_total_rev_b:.0f}B/yr revenue  |  ${tam_total_margin_b:.0f}B/yr margin")
print(f"  Addressable markets: {len(country_tam)}")

# Aggregate to country level (for map labels — zones/BAs rolled up to parent country)
map_country_tam = country_tam.groupby("country_name").agg(
    n_vents=("n_vents_serving", "max"),
    demand_gw=("demand_avg_gw", "sum"),
    rev_b=("annual_revenue_b", "sum"),
    margin_b=("annual_margin_b", "sum"),
).sort_values("rev_b", ascending=False)

# ── US BA saturation stats (for map annotation) ──
us_prof = gdf_vents[gdf_vents["nearest_country"].str.contains("United States", na=False)
                    & gdf_vents["lcoe_MWh"].notna()].copy()
if len(us_prof):
    _ba_supply = us_prof.groupby("ba_code")["net_power_mw"].sum() / 1000  # GW
    _ba_demand = us_prof.groupby("ba_code")["grid_demand_avg_mw"].first() / 1000  # GW
    _ba_sat = {}
    for ba in _ba_supply.index:
        sup = _ba_supply.get(ba, 0)
        dem = _ba_demand.get(ba, 0)
        sat = (sup / dem * 100) if dem > 0 else 0
        _ba_sat[ba] = (sup, dem, sat)
    print(f"\n  US BA saturation:")
    for ba, (s, d, pct) in sorted(_ba_sat.items(), key=lambda x: -x[1][0]):
        print(f"    {ba:6s}  {s:5.1f} GW supply / {d:5.1f} GW demand = {pct:.0f}%")

# ── 12b. Pacific-centered equirectangular projection ─────────────────────────
# Shift all longitudes so the Pacific Ocean is in the centre of the map.
MAP_CENTER_LON = -150  # 150°W — Pacific-centred (Asia on left, Americas on right)

def _shift_lon(lon):
    """Shift a longitude value so MAP_CENTER_LON maps to 0 on the plot axis."""
    s = lon - MAP_CENTER_LON
    return s + 360 if s < -180 else s - 360 if s > 180 else s

def _shift_geometry(geom):
    """Shift a shapely geometry's x-coordinates by MAP_CENTER_LON, wrapping at ±180."""
    from shapely.ops import transform as _stransform
    return _stransform(lambda x, y, z=None: (_shift_lon_arr(x), y), geom)

_shift_lon_vec = np.vectorize(_shift_lon)

def _shift_lon_arr(x):
    """Numpy-friendly longitude shifter (works on arrays and scalars)."""
    x = np.asarray(x, dtype=np.float64)
    s = x - MAP_CENTER_LON
    s = np.where(s < -180, s + 360, s)
    s = np.where(s >  180, s - 360, s)
    return s

# Shift world polygons for plotting — clip & translate to avoid polygon wrapping artefacts
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

def _shift_world_robust(gdf, center_lon):
    """Split world polygons at the new antimeridian and reassemble, shifted.

    Uses clip-and-translate (no coordinate wrapping) so polygon rings stay
    topologically valid.  The result has x-coordinates in [−180, 180] with
    center_lon mapped to x = 0.
    """
    from shapely.affinity import translate as _translate

    # The cut line (new antimeridian) = opposite side of globe from center_lon
    _cut = ((center_lon + 360) % 360) - 180   # e.g. center=-150 → cut=30°

    _right_box = box(_cut, -90, 180, 90)     # [_cut, 180]
    _left_box  = box(-180, -90, _cut, 90)    # [-180, _cut]

    # Right half [_cut, 180]:  maps to the LEFT side of the plot
    #   _cut → −180 (left edge)  ⇒  xoff_r = −180 − _cut
    _xoff_r = -180 - _cut
    # Left half [−180, _cut]:  maps to the RIGHT side of the plot
    #   −180 → −180 + (360 − (_cut − (−180))) = _cut shifted right
    #   We want _cut → +180 (right edge)  ⇒  xoff_l = 180 − _cut
    _xoff_l = 180 - _cut

    rows = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            rows.append(row)
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)

        try:
            g_right = geom.intersection(_right_box)
        except Exception:
            g_right = geom.buffer(0).intersection(_right_box)
        try:
            g_left = geom.intersection(_left_box)
        except Exception:
            g_left = geom.buffer(0).intersection(_left_box)

        parts = []
        if not g_right.is_empty:
            parts.append(_translate(g_right, xoff=_xoff_r))
        if not g_left.is_empty:
            parts.append(_translate(g_left, xoff=_xoff_l))

        if parts:
            try:
                merged = unary_union(parts)
            except Exception:
                merged = unary_union([p.buffer(0) for p in parts])
            new_row = row.copy()
            new_row["geometry"] = merged
            rows.append(new_row)
        else:
            rows.append(row)

    return gpd.GeoDataFrame(rows, crs=gdf.crs)

_world_shifted = _shift_world_robust(world, MAP_CENTER_LON)

valid_w = gdf_vents[gdf_vents["lcoe_MWh"].notna()].copy()

# ── 12c. Country-level LCOE heatmap (best LCOE per country) ────────────────
# Use pairs_df to color ALL countries reachable by any vent (not just "best market")
# Each pair already has LCOE computed for the specific cable distance to that country
_valid_pairs = pairs_df[pairs_df["lcoe_MWh"].notna()].copy()
country_best_lcoe = _valid_pairs.groupby("country_name")["lcoe_MWh"].min().to_dict()
# Map to the world GeoDataFrame (original + shifted copy for plotting)
world["best_lcoe"] = world["NAME"].map(country_best_lcoe)
_world_shifted["best_lcoe"] = _world_shifted["NAME"].map(country_best_lcoe)

# Country vent counts (how many vents can reach each country)
country_vent_counts = _valid_pairs.groupby("country_name")["vent_idx"].nunique().to_dict()
print(f"  Countries with reachable vents: {len(country_best_lcoe)} "
      f"(was {valid_w['nearest_country'].nunique()} with single-country)")

# LCOE color mapping for countries
lcoe_cmap_c = LinearSegmentedColormap.from_list(
    "lcoe_country", ["#F97316", "#FDBA74", "#FDE68A", "#93C5FD", "#3B82F6"], N=256)  # orange (low/favorable) → blue (high/unfavorable)

# ── 12c2. Build coverage gradient grid (distance from landing points) ──────
print("  Building coverage gradient grid...")
_FADE_KM = 750.0   # distance at which intensity fades to zero (matches MAX_CABLE_DISTANCE_KM)

# Extract all landing points from valid pairs
_lp = _valid_pairs[_valid_pairs["landing_lat"].notna()].copy()
_landing_lons = _lp["landing_lon"].values
_landing_lats = _lp["landing_lat"].values

# Also add actual vent locations as additional "source" points (they radiate outward)
_vent_lons = valid_w["longitude"].values
_vent_lats = valid_w["latitude"].values
_all_src_lons = np.concatenate([_landing_lons, _vent_lons])
_all_src_lats = np.concatenate([_landing_lats, _vent_lats])

# 1° resolution grid (original lon for haversine, shifted for plotting/sjoin)
_glon = np.arange(-180, 180, 1.0)
_glat = np.arange(-70, 76, 1.0)
_grid_lon, _grid_lat = np.meshgrid(_glon, _glat)
_flat_lon = _grid_lon.ravel().astype(np.float64)
_flat_lat = _grid_lat.ravel().astype(np.float64)

# Min distance from each grid cell to nearest landing/vent point (uses real coords)
_dist_mat = haversine_matrix(_flat_lon, _flat_lat,
                             _all_src_lons.astype(np.float64),
                             _all_src_lats.astype(np.float64))
_min_dist = _dist_mat.min(axis=1)
_intensity = np.clip(1.0 - _min_dist / _FADE_KM, 0, 1)

# Shift grid longitudes using the same translate offsets as the polygon shift
_MAP_CUT = ((MAP_CENTER_LON + 360) % 360) - 180   # same formula as _cut in _shift_world_robust
_flat_lon_s = np.where(_flat_lon >= _MAP_CUT,
                       _flat_lon + (-180 - _MAP_CUT),   # xoff_r
                       _flat_lon + ( 180 - _MAP_CUT))   # xoff_l

# Spatial join: keep only grid points inside reachable country polygons (shifted)
_ws_pre = _world_shifted[_world_shifted["best_lcoe"].notna()].copy()
_grid_gdf = gpd.GeoDataFrame(
    {"intensity": _intensity, "idx": np.arange(len(_flat_lon_s)),
     "lon_s": _flat_lon_s},
    geometry=gpd.points_from_xy(_flat_lon_s, _flat_lat),
    crs="EPSG:4326"
)
_inside = gpd.sjoin(_grid_gdf, _ws_pre[["geometry", "best_lcoe", "NAME"]],
                    predicate="within", how="inner")
print(f"  Coverage grid: {len(_flat_lon_s)} cells → {len(_inside)} inside reachable countries")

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

# ── 12f. Render world map (Pacific-centered, shifted geometries) ─────────────
# Countries without vents: dark slate
_ws_no = _world_shifted[_world_shifted["best_lcoe"].isna()]
_ws_no.plot(ax=ax_map, color="#141B2D", edgecolor="#1E293B", linewidth=0.3)

# Countries with vents: dim base fill (keeps country borders visible)
world_with = _world_shifted[_world_shifted["best_lcoe"].notna()].copy()
vmin_lcoe = 35
vmax_lcoe = 200
if len(world_with):
    world_with.plot(ax=ax_map, column="best_lcoe", cmap=lcoe_cmap_c,
                    vmin=vmin_lcoe, vmax=vmax_lcoe,
                    edgecolor="#334155", linewidth=0.5, alpha=0.15)

# Coverage gradient overlay: scatter colored by LCOE, alpha by distance intensity
if len(_inside):
    _norm = plt.Normalize(vmin=vmin_lcoe, vmax=vmax_lcoe)
    _colors = lcoe_cmap_c(_norm(_inside["best_lcoe"].values))
    # Modulate alpha by distance intensity (min 0.05 to keep faint trace)
    _alphas = np.clip(_inside["intensity"].values * 0.85 + 0.05, 0.05, 0.90)
    _colors[:, 3] = _alphas
    ax_map.scatter(
        _inside.geometry.x, _inside.geometry.y,
        c=_colors, s=7, edgecolor="none", zorder=2, marker="s")

# Vent markers (all vents as small dots for context) — shifted longitudes
ax_map.scatter(_shift_lon_arr(valid_w["longitude"].values), valid_w["latitude"],
               s=12, c="#FFFFFF", alpha=0.4, edgecolor="none", zorder=4)

# Highlight labeled sites with larger marker — shifted longitudes
ax_map.scatter(_shift_lon_arr(label_sites["longitude"].values), label_sites["latitude"],
               s=50, c="#00F5FF", edgecolor="white", linewidth=0.8,
               zorder=6, alpha=0.9)

# ── Country TAM labels (top markets by revenue) ──────────────────────────────
if SHOW_COUNTRY_TAM_LABELS:
    _TAM_LABEL_OFFSETS = {
        # Manual offsets for countries where centroid clashes with vent callouts
        "Taiwan":                       (6, -8),
        "United States of America":     (-15, -12),
        "Japan":                        (12, 5),
        "France":                       (0, -5),
        "New Zealand":                  (5, -5),
        "United Kingdom":               (-3, 5),
        "Guatemala":                    (-8, -5),
    }
    for _cn, _tr in map_country_tam.head(10).iterrows():
        _match = _world_shifted[_world_shifted["NAME"] == _cn]
        if len(_match) == 0:
            continue
        _pt = _match.geometry.representative_point().iloc[0]
        _dx, _dy = _TAM_LABEL_OFFSETS.get(_cn, (0, 0))
        _lbl = f"{_cn[:16]}\n${_tr.rev_b:.1f}B | {_tr.demand_gw:.0f} GW"
        ax_map.text(
            _pt.x + _dx, _pt.y + _dy, _lbl,
            fontsize=5.5, color="#FFFFFF", family="monospace",
            fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="#0A0E27", alpha=0.85,
                      edgecolor="#64748B", linewidth=0.5,
                      boxstyle="round,pad=0.2"),
            zorder=8)

# ── US Grid Saturation annotation ─────────────────────────────────────────
if SHOW_US_SATURATION_BOX and len(us_prof) and _ba_sat:
    _sat_lines = ["US GRID ACCESS"]
    for _ba in sorted(_ba_sat, key=lambda b: -_ba_sat[b][0]):
        _s, _d, _p = _ba_sat[_ba]
        _ba_short = {"BPAT": "PNW", "CISO": "CA", "HEC": "HI"}.get(_ba, _ba)
        _sat_lines.append(f"  {_ba_short}: {_s:.1f} GW / {_d:.1f} GW demand ({_p:.0f}%)")
    _sat_lines.append("  East Coast: 0 GW — no vent access")
    _us_sat_text = "\n".join(_sat_lines)
    ax_map.annotate(
        _us_sat_text,
        xy=(_shift_lon(-124), 46),
        xytext=(_shift_lon(-55), 58),
        fontsize=5.5, color="#FF9F43", family="monospace", fontweight="bold",
        bbox=dict(facecolor="#0A0E27", alpha=0.95,
                  edgecolor="#FF9F43", linewidth=1.2,
                  boxstyle="round,pad=0.4"),
        arrowprops=dict(arrowstyle="->", color="#FF9F43", lw=1.0),
        zorder=11)

# Map bounds and styling — Pacific-centered (shifted: -180 to +180 around MAP_CENTER_LON)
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
# ── Initial offset hints (ocean-side preference) ─────────────────────────────
# These set the *preferred* direction for each label.  The automatic overlap
# resolver below will nudge labels further if any bounding boxes collide.
_OFFSETS = {
    # Western Pacific / Asia — ocean is east / south → label right
    "SPOT, Yonaguni Knoll IV":          (  5,  -8),
    "Myojin Knoll":                     (  5,   6),
    "Kagoshima Bay":                    (  5,  -5),
    "SuSu Knolls":                      (  5,   5),
    "Clark volcano":                    (  5,  -5),
    # SW Pacific — ocean north / east → label right
    "Calypso Vents":                    (  5,   5),
    "Brothers volcano":                 (  5,  -5),
    # Central Pacific — open ocean
    "Loihi Seamount":                   (  5,  -5),
    # Eastern Pacific — ocean is west → label left
    "Magic Mountain":                   (-25,   5),
    "Sasquatch Field":                  (-25,  -5),
    "NESCA":                            (-25,  -5),
    "Sea Cliff":                        (-25,   5),
    "Guaymas Basin, Southern Trough":   (-25,   5),
    "Pescadero Basin, Auka":            (-25,  -5),
    "EPR, 21 N":                        (-25,  -5),
    # Atlantic / Europe
    "Grimsey Field":                    (-25,  -5),
    "Loki's Castle":                    (-25,  -5),
    "Kolumbo":                          (  5,   5),
    "Yokosuka":                         (  5,   5),
    "SPOT, Hatoma Knoll":               (  5,  -5),
}

# ── Estimate label bounding-box size in data (degree) coordinates ────────────
# Figure is 32 × 18 in;  axes span 370° × 150°.
# A 4-line monospace label at fontsize 6 is roughly:
#   width  ≈ 28 chars × 0.048 in ≈ 1.34 in → 1.34 × (370 / (32 × 0.96)) ≈ 16.1°
#   height ≈ 4 lines  × 0.10 in  ≈ 0.40 in → 0.40 × (150 / (18 × 0.88)) ≈  3.8°
# With padding (boxstyle round,pad=0.35) add ~2° each side → total ~20° × ~8°
_LABEL_W = 20.0   # estimated label width in degrees
_LABEL_H =  9.0   # estimated label height in degrees
_PAD     =  1.5   # minimum gap between labels in degrees

# ── Build label records with initial positions ───────────────────────────────
_labels = []
for _, r in label_sites.iterrows():
    site_full = str(r["name_id"])
    site = site_full[:28]
    lcoe_val = r["lcoe_MWh"]
    dist_km = r["cable_distance_km"]
    loss_pct = r["cable_loss_pct"]
    psize = str(r.get("plant_size", "—"))
    cn = str(r["nearest_country"])
    n_cluster = int(r["_n_in_cluster"])

    if lcoe_val < 45:
        box_color = "#22C55E"; text_color = "#22C55E"
    elif lcoe_val < 80:
        box_color = "#86EFAC"; text_color = "#86EFAC"
    elif lcoe_val < 150:
        box_color = "#FCD34D"; text_color = "#FCD34D"
    else:
        box_color = "#EF4444"; text_color = "#EF4444"

    cluster_note = f"  (+{n_cluster - 1} nearby)" if n_cluster > 1 else ""
    ws_val = r.get("wholesale_MWh", 0)
    zone = str(r.get("zone_code", "")) if pd.notna(r.get("zone_code")) else ""
    market_str = zone if zone else cn[:18]
    label_text = (
        f"{site}{cluster_note}\n"
        f"LCOE: ${lcoe_val:.1f}  |  WS: ${ws_val:.0f}/MWh\n"
        f"Market: {market_str}  |  {psize}\n"
        f"Dist: {dist_km:.0f} km  |  {loss_pct:.1f}% loss"
    )

    dx, dy = _OFFSETS.get(site_full, _OFFSETS.get(cn, (8, -5)))
    vx = _shift_lon(r["longitude"])
    vy = r["latitude"]

    _labels.append(dict(
        name=site_full, vx=vx, vy=vy,
        dx=dx, dy=dy,
        text=label_text, box_color=box_color, text_color=text_color,
    ))

# ── Automatic overlap resolver ───────────────────────────────────────────────
# Iteratively nudge labels vertically until no bounding boxes overlap.
# Preserves the ocean-side (dx) direction; only adjusts dy.
def _label_bbox(lb):
    """Return (x0, y0, x1, y1) for a label's bounding box."""
    ax = lb["vx"] + lb["dx"]           # left edge of text (ha="left")
    cy = lb["vy"] + lb["dy"]           # vertical centre (va="center")
    return (ax, cy - _LABEL_H / 2, ax + _LABEL_W, cy + _LABEL_H / 2)

def _boxes_overlap(b1, b2):
    """Check if two (x0, y0, x1, y1) boxes overlap (with padding)."""
    return not (b1[2] + _PAD < b2[0] or b2[2] + _PAD < b1[0] or
                b1[3] + _PAD < b2[1] or b2[3] + _PAD < b1[1])

# Sort labels top-to-bottom (highest latitude first) so the greedy sweep is
# deterministic: when two labels collide the *lower* one gets pushed down.
_labels.sort(key=lambda lb: -(lb["vy"] + lb["dy"]))

_MAX_ITERS = 60
for _iter in range(_MAX_ITERS):
    _any_moved = False
    for i in range(len(_labels)):
        for j in range(i + 1, len(_labels)):
            bi = _label_bbox(_labels[i])
            bj = _label_bbox(_labels[j])
            if not _boxes_overlap(bi, bj):
                continue
            # Vertical overlap amount (positive = overlapping)
            oy = min(bi[3], bj[3]) - max(bi[1], bj[1]) + _PAD
            if oy <= 0:
                continue
            # Also check horizontal overlap — skip if boxes don't share x-range
            ox = min(bi[2], bj[2]) - max(bi[0], bj[0]) + _PAD
            if ox <= 0:
                continue
            # Push the lower label (j, since sorted top-down) further down
            # by the full overlap amount.  This avoids oscillation.
            _labels[j]["dy"] -= oy
            _any_moved = True
    if not _any_moved:
        break

if _iter > 0:
    print(f"  Label overlap resolver: {_iter + 1} iterations")

# ── Render labels at their resolved positions ────────────────────────────────
for lb in _labels:
    ax_map.annotate(
        lb["text"],
        xy=(lb["vx"], lb["vy"]),
        xytext=(lb["vx"] + lb["dx"], lb["vy"] + lb["dy"]),
        fontsize=6.0, color=lb["text_color"], family="monospace",
        fontweight="bold",
        va="center", ha="left",
        bbox=dict(facecolor="#0A0E27", alpha=0.93,
                  edgecolor=lb["box_color"], linewidth=1.2,
                  boxstyle="round,pad=0.35"),
        arrowprops=dict(arrowstyle="->", color=lb["box_color"],
                        lw=1.0, connectionstyle="arc3,rad=0.12"),
        zorder=10)

# ── 12h. Colorbar ───────────────────────────────────────────────────────────
ax_cbar = fig3.add_axes([0.30, 0.02, 0.40, 0.015])
sm_c = plt.cm.ScalarMappable(cmap=lcoe_cmap_c,
                              norm=plt.Normalize(vmin=vmin_lcoe, vmax=vmax_lcoe))
sm_c.set_array([])
cb_c = fig3.colorbar(sm_c, cax=ax_cbar, orientation="horizontal")
cb_c.ax.tick_params(colors="#E2E8F0", labelsize=9)
cb_c.set_label("Best LCOE by Country ($/MWh)  —  brightness = proximity to cable landing",
               color="#E2E8F0", fontsize=10, fontweight="600", family="monospace")

# ── 12i. Summary text (bottom-right corner) ─────────────────────────────────
_n_regional = len(pairs_df[pairs_df["zone_code"].notna()]["country_name"].str.upper().unique())
_n_zoned_pairs = len(pairs_df[pairs_df["zone_code"].notna()])
summary = (f"{len(valid_w)} vents  |  {len(prof)} profitable  |  "
           f"{tam_total_gw:.0f} GW addressable  |  "
           f"${tam_total_rev_b:.0f}B/yr TAM  |  ${tam_total_margin_b:.0f}B/yr margin\n"
           f"{len(country_best_lcoe)} countries reachable  |  "
           f"{len(country_tam)} addressable markets  |  "
           f"Avg LCOE ${avg_lcoe_prof:.0f}  |  Avg WS ${avg_ws_prof:.0f}/MWh")
ax_map.text(0.99, 0.01, summary, transform=ax_map.transAxes,
            fontsize=7.5, color="#94A3B8", family="monospace",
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
# SECTION 13: INTERACTIVE 3D GLOBE (Plotly)
###############################################################################
print("\n" + "=" * 80)
print("SECTION 13: GENERATING INTERACTIVE 3D GLOBE")
print("=" * 80)

import plotly.graph_objects as go

# ── 13a. Prepare vent data for globe ──────────────────────────────────────────
_globe_vents = gdf_vents[gdf_vents["lcoe_MWh"].notna()].copy()
_globe_prof  = _globe_vents[_globe_vents["cost_advantage"] > 0].copy()
_globe_unprof = _globe_vents[_globe_vents["cost_advantage"] <= 0].copy()

# ── 13b. Prepare cable lines (vent → landing point for profitable pairs) ─────
_globe_pairs = pairs_out[
    (pairs_out["cost_advantage"] > 0) &
    (pairs_out["landing_lat"].notna()) &
    (pairs_out["is_best"] == True)
].copy()

# Build line segments: each cable is vent→landing, separated by None for plotly
_cable_lons, _cable_lats = [], []
for _, pr in _globe_pairs.iterrows():
    _cable_lons += [pr["longitude"], pr["landing_lon"], None]
    _cable_lats += [pr["latitude"],  pr["landing_lat"],  None]

# ── 13c. Country choropleth data (best LCOE per country) ─────────────────────
_country_lcoe_df = pd.DataFrame([
    {"iso3": k, "best_lcoe": v}
    for k, v in _valid_pairs.groupby("country_iso3")["lcoe_MWh"].min().items()
    if pd.notna(v)
])

# ── 13d. Build the globe figure ──────────────────────────────────────────────
fig_globe = go.Figure()

# Country choropleth (LCOE heatmap)
if len(_country_lcoe_df):
    fig_globe.add_trace(go.Choropleth(
        locations=_country_lcoe_df["iso3"],
        z=_country_lcoe_df["best_lcoe"],
        colorscale=[[i / 50, to_hex(lcoe_cmap_c(i / 50))] for i in range(51)],
        zmin=35, zmax=200,
        marker_line_color="#1E293B",
        marker_line_width=0.5,
        colorbar=dict(
            title=dict(text="Best LCOE<br>$/MWh", font=dict(color="#E2E8F0", size=12)),
            tickfont=dict(color="#E2E8F0", size=10),
            bgcolor="rgba(10,14,39,0.8)",
            bordercolor="#334155",
            len=0.5, y=0.5, x=0.02,
        ),
        showscale=True,
        hovertemplate="<b>%{text}</b><br>Best LCOE: $%{z:.1f}/MWh<extra></extra>",
        text=_country_lcoe_df["iso3"],
    ))

# Cable lines (vent → landing)
fig_globe.add_trace(go.Scattergeo(
    lon=_cable_lons, lat=_cable_lats,
    mode="lines",
    line=dict(width=1.2, color="#00F5FF"),
    opacity=0.4,
    hoverinfo="skip",
    showlegend=False,
))

# Unprofitable vents (dim markers)
if len(_globe_unprof):
    fig_globe.add_trace(go.Scattergeo(
        lon=_globe_unprof["longitude"],
        lat=_globe_unprof["latitude"],
        mode="markers",
        marker=dict(size=4, color="#64748B", opacity=0.5),
        name="Unprofitable vents",
        hovertemplate=(
            "<b>%{text}</b><br>"
            "LCOE: $%{customdata[0]:.1f}/MWh<br>"
            "Temp: %{customdata[1]:.0f}°C<br>"
            "Cable: %{customdata[2]:.0f} km<br>"
            "Loss: %{customdata[3]:.1f}%<br>"
            "Market: %{customdata[4]}<br>"
            "<extra>Unprofitable</extra>"
        ),
        text=_globe_unprof["name_id"],
        customdata=_globe_unprof[["lcoe_MWh", "maximum_temperature",
                                   "cable_distance_km", "cable_loss_pct",
                                   "nearest_country"]].values,
    ))

# Profitable vents (bright markers, sized by net power)
if len(_globe_prof):
    _sizes = _globe_prof["net_power_mw"].clip(10, 1000)
    _size_scaled = 5 + (_sizes / _sizes.max()) * 15

    # Color by LCOE — orange=low, blue=high (matching the static map)
    _lcoe_vals = _globe_prof["lcoe_MWh"].values
    _lcoe_norm = np.clip((_lcoe_vals - 35) / (200 - 35), 0, 1)

    fig_globe.add_trace(go.Scattergeo(
        lon=_globe_prof["longitude"],
        lat=_globe_prof["latitude"],
        mode="markers",
        marker=dict(
            size=_size_scaled,
            color=_globe_prof["lcoe_MWh"],
            colorscale=[
                [0.0, "#F97316"],
                [0.25, "#FDBA74"],
                [0.5,  "#FDE68A"],
                [0.75, "#93C5FD"],
                [1.0,  "#3B82F6"],
            ],
            cmin=35, cmax=200,
            line=dict(width=0.8, color="white"),
            opacity=0.9,
            showscale=False,
        ),
        name="Profitable vents",
        hovertemplate=(
            "<b>%{text}</b><br>"
            "LCOE: $%{customdata[0]:.1f}/MWh  |  WS: $%{customdata[1]:.0f}/MWh<br>"
            "Advantage: $%{customdata[2]:.1f}/MWh<br>"
            "Temp: %{customdata[3]:.0f}°C  |  Plant: %{customdata[4]}<br>"
            "Cable: %{customdata[5]:.0f} km  |  Loss: %{customdata[6]:.1f}%<br>"
            "Net: %{customdata[7]:.0f} MW  |  Market: %{customdata[8]}<br>"
            "<extra>Profitable</extra>"
        ),
        text=_globe_prof["name_id"],
        customdata=_globe_prof[["lcoe_MWh", "wholesale_MWh", "cost_advantage",
                                 "maximum_temperature", "plant_size",
                                 "cable_distance_km", "cable_loss_pct",
                                 "net_power_mw", "nearest_country"]].values,
    ))

# ── 13e. Layout — dark theme, orthographic projection, Pacific-centered ──────
fig_globe.update_layout(
    title=dict(
        text=(f"<b>Global Hydrothermal Vent LCOE — Interactive Globe</b><br>"
              f"<sub>{len(_globe_prof)} profitable vents  |  "
              f"{tam_total_gw:.0f} GW addressable  |  "
              f"${tam_total_rev_b:.0f}B/yr TAM  |  "
              f"${tam_total_margin_b:.0f}B/yr margin</sub>"),
        font=dict(color="#E2E8F0", size=16, family="monospace"),
        x=0.5,
    ),
    geo=dict(
        projection_type="orthographic",
        projection_rotation=dict(lon=-150, lat=15, roll=0),
        showland=True,
        landcolor="#141B2D",
        showocean=True,
        oceancolor="#0A0E27",
        showlakes=False,
        showcountries=True,
        countrycolor="#1E293B",
        countrywidth=0.5,
        showcoastlines=True,
        coastlinecolor="#334155",
        coastlinewidth=0.5,
        showframe=False,
        bgcolor="#0A0E27",
    ),
    paper_bgcolor="#0A0E27",
    plot_bgcolor="#0A0E27",
    legend=dict(
        font=dict(color="#E2E8F0", size=11, family="monospace"),
        bgcolor="rgba(10,14,39,0.8)",
        bordercolor="#334155",
        borderwidth=1,
        x=0.98, y=0.98, xanchor="right", yanchor="top",
    ),
    margin=dict(l=0, r=0, t=60, b=0),
    height=800,
)

# ── 13f. Save interactive HTML ────────────────────────────────────────────────
globe_path = OUTPUT_DIR / "world_lcoe_globe.html"
fig_globe.write_html(
    str(globe_path),
    include_plotlyjs=True,
    full_html=True,
    config={
        "scrollZoom": True,
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    }
)
print(f"  Saved interactive globe → {globe_path}")

# ── 13g. Rotating globe GIF ──────────────────────────────────────────────────
print("  Rendering rotating globe GIF (this may take a minute)...")
from PIL import Image
import io

_GIF_FRAMES   = 120         # total frames in one full rotation
_GIF_DURATION = 60          # ms per frame (~17 fps, smooth)
_GIF_WIDTH    = 800
_GIF_HEIGHT   = 850          # slightly taller to accommodate title
_START_LON    = -150         # start facing the Pacific

# Temporarily simplify title for GIF and hide legend/colorbar for cleaner look
fig_globe.update_layout(
    title=dict(
        text="<b>Global Hydrothermal Vent LCOE</b>",
        font=dict(color="#E2E8F0", size=14, family="monospace"),
        x=0.5, y=0.97,
    ),
    showlegend=False,
)
# Hide the choropleth colorbar for GIF
for trace in fig_globe.data:
    if hasattr(trace, "showscale"):
        trace.showscale = False

_frames = []
for _fi in range(_GIF_FRAMES):
    _lon = _START_LON + (_fi / _GIF_FRAMES) * 360
    fig_globe.update_layout(
        geo_projection_rotation_lon=_lon,
        width=_GIF_WIDTH, height=_GIF_HEIGHT,
        margin=dict(l=0, r=0, t=45, b=0),
    )
    _png = fig_globe.to_image(format="png", width=_GIF_WIDTH, height=_GIF_HEIGHT)
    _frames.append(Image.open(io.BytesIO(_png)).convert("RGBA"))
    if (_fi + 1) % 20 == 0:
        print(f"    Frame {_fi + 1}/{_GIF_FRAMES}")

# Restore full title/legend for the interactive HTML (already saved)
fig_globe.update_layout(
    title=dict(
        text=(f"<b>Global Hydrothermal Vent LCOE — Interactive Globe</b><br>"
              f"<sub>{len(_globe_prof)} profitable vents  |  "
              f"{tam_total_gw:.0f} GW addressable  |  "
              f"${tam_total_rev_b:.0f}B/yr TAM  |  "
              f"${tam_total_margin_b:.0f}B/yr margin</sub>"),
        font=dict(color="#E2E8F0", size=16, family="monospace"),
        x=0.5,
    ),
    showlegend=True,
)

# Save as GIF
gif_path = OUTPUT_DIR / "world_lcoe_globe_rotating.gif"
_frames[0].save(
    str(gif_path),
    save_all=True,
    append_images=_frames[1:],
    duration=_GIF_DURATION,
    loop=0,               # loop forever
    optimize=True,
)
print(f"  Saved rotating globe GIF → {gif_path}")
print(f"    {len(_frames)} frames, {_GIF_DURATION}ms/frame, "
      f"{len(_frames) * _GIF_DURATION / 1000:.1f}s per rotation")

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
