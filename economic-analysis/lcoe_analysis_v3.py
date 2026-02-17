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
import matplotlib.patheffects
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

    # Current calculation — per-conductor current for loss/sizing
    if is_ac:
        # AC three-phase: total current, then split across 3 conductors for losses
        I_total = (gross_mw * 1e6) / (math.sqrt(3) * V_kV * 1e3 * 0.95)
        current = I_total  # per-phase current (already per-conductor for 3-phase)
        mva     = gross_mw / (math.sqrt(3) * 0.95)
    else:
        # HVDC bipole: PF=1.0 for DC; current splits across n_conductors (2 poles)
        I_total = (gross_mw * 1e6) / (V_kV * 1e3)  # No PF derating for DC
        current = I_total / n_cond                    # Per-pole current
        mva     = gross_mw  # used only for AC substation components

    # Cable physical properties (per-conductor)
    csa = current * 0.3551 + 0.0001          # cross-section area mm²
    R   = 1.724e-8 * distance_km * 1000 / (csa / 1e6)  # resistance Ω per conductor
    cable_loss_kw = n_cond * current**2 * R / 1000       # total loss across all conductors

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

    # Cable CAPEX — all components already sized for gross_mw, no further scaling
    cable_capex = cable_mat + inst_cost + off_sub + on_sub

    return total_loss_kw, cable_capex, net_mw


def _solve_gross_mw(net_target_mw, distance_km, p):
    """Iteratively solve for Gross MW that delivers net_target_mw after losses.
    The circular dependency: Gross → cable loss → Net, where losses depend on Gross.
    Uses simple bisection (no scipy dependency).
    Returns gross_mw, or None if infeasible (losses exceed generation).
    """
    # Check feasibility: even at 10x gross, can we deliver net_target?
    hi = net_target_mw * 10.0
    _, _, net_at_hi = _compute_cable_and_losses(hi, distance_km, p)
    if net_at_hi < net_target_mw:
        return None  # Infeasible — cable too long for this plant size

    lo = net_target_mw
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
    Returns (float('inf'), 100.0, 0, 0) if cable distance makes delivery infeasible.
    """
    p = PLANT_SIZES[size_label]
    net_target = p["net_mw"]
    capex_base = p["capex_base"]
    strike     = p["strike_price"]

    # Solve for Gross MW that yields net_target after cable + substation losses
    gross_mw = _solve_gross_mw(net_target, distance_km, p)
    if gross_mw is None:
        return float('inf'), 100.0, 0, 0  # Infeasible

    total_loss_kw, cable_capex, net_mw = _compute_cable_and_losses(
        gross_mw, distance_km, p)

    if net_mw <= 0:
        return float('inf'), 100.0, 0, 0  # Infeasible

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
#              10m NAME field.  Used to size plants for non-US grids.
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

# ── 1b. Add manual vent points for Red Sea / Gulf of Aden ─────────────────
# The Red Sea has an active spreading center with documented high-temperature
# hydrothermal activity (Atlantis II Deep brines >250 C, Kebrit/Nereus/Shaban
# deeps), and the Gulf of Aden extends the East African Rift into the ocean.
# These sites are absent from the InterRidge database but represent real
# geothermal potential along the Red Sea Rift axis.
_manual_vents = pd.DataFrame([
    {"name_id": "Atlantis II Deep (Red Sea)",       "latitude": 21.33, "longitude": 38.05,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Red Sea Rift",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, confirmed"},
    {"name_id": "Kebrit Deep (Red Sea)",             "latitude": 24.72, "longitude": 36.27,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Red Sea Rift",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, confirmed"},
    {"name_id": "Nereus Deep (Red Sea)",             "latitude": 23.20, "longitude": 37.45,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Red Sea Rift",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, confirmed"},
    {"name_id": "Shaban Deep (Red Sea)",             "latitude": 26.22, "longitude": 35.35,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Red Sea Rift",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, confirmed"},
    {"name_id": "Southern Red Sea Rift",             "latitude": 15.50, "longitude": 41.80,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Red Sea Rift",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, inferred"},
    {"name_id": "Gulf of Tadjoura (Djibouti)",       "latitude": 11.60, "longitude": 43.25,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Gulf of Aden",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, inferred"},
    {"name_id": "Gulf of Aden Spreading Center",     "latitude": 12.40, "longitude": 47.00,
     "maximum_temperature": 250, "ocean": "Indian", "region": "Gulf of Aden",
     "tectonic_setting": "mid-ocean ridge", "activity": "active, inferred"},
])
# Fill missing columns so concat works cleanly
for _col in vents.columns:
    if _col not in _manual_vents.columns:
        _manual_vents[_col] = np.nan
_manual_vents = _manual_vents[vents.columns]  # match column order
vents = pd.concat([vents, _manual_vents], ignore_index=True)
print(f"  Added {len(_manual_vents)} manual vents (Red Sea / Gulf of Aden)")

gdf_vents = gpd.GeoDataFrame(
    vents, geometry=gpd.points_from_xy(vents["longitude"], vents["latitude"]),
    crs="EPSG:4326")
print(f"  Total vents: {len(gdf_vents)} (>= 200 C)")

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
    "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip")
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
        {"code": "CN-SW",  "name": "Southwest Grid",
         "anchor_lat": 30.57, "anchor_lon": 104.07,
         "wholesale_usd_mwh": 48.0, "source": "NDRC SW ~CNY0.34/kWh (Sichuan/Yunnan)",
         "consumption_twh": 1220.0},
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
        ba_codes_p.append("")          # Non-US vents have no US BA code
        ba_names_p.append("")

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
# NOTE: _CF (capacity factor) applies to supply-side (plant output), NOT demand.
# TAM revenue uses baseload demand directly — no CF reduction on demand.
market_agg["annual_revenue_b"] = (market_agg["baseload_twh"] * 1e6
                                  * market_agg["wholesale_MWh"] / 1e9)
market_agg["annual_margin_b"]  = (market_agg["baseload_twh"] * 1e6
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

# ── 12d. Major cities served by profitable vents ──────────────────────────
# Map each addressable market to its principal demand city.
# Keys match market_key values from country_tam (country name, or "Country:Zone",
# or "US:BA").
MAJOR_CITIES = {
    # East Asia
    "China:CN-E":       ("Shanghai",       31.23,  121.47),
    "South Korea":      ("Seoul",          37.57,  126.98),
    "Taiwan":           ("Taipei",         25.03,  121.57),
    "Japan:JP-TKY":     ("Tokyo",          35.68,  139.69),
    "Japan:JP-KYU":     ("Fukuoka",        33.59,  130.40),
    # Southeast Asia / Oceania
    "Indonesia":        ("Jakarta",        -6.21,  106.85),
    "Philippines":      ("Manila",         14.60,  120.98),
    "New Zealand":      ("Auckland",      -36.85,  174.76),
    # Europe
    "Italy":            ("Rome",           41.90,   12.50),
    "France":           ("Paris",          48.86,    2.35),
    "Turkey":           ("Istanbul",       41.01,   28.98),
    "Norway":           ("Oslo",           59.91,   10.75),
    "Greece":           ("Athens",         37.98,   23.73),
    "Iceland":          ("Reykjavik",      64.15,  -21.94),
    # Americas
    "Mexico":           ("Mexico City",    19.43,  -99.13),
    "US:CISO":          ("San Francisco",   37.77, -122.42),
    "US:BPAT":          ("Seattle",        47.61, -122.33),
    "US:HEC":           ("Honolulu",       21.31, -157.86),
    "Canada:CA-BC":     ("Vancouver",      49.28, -123.12),
}

# Build city label data by joining with country_tam
_city_labels_data = []
for _, row in country_tam.iterrows():
    mk = row["market_key"]
    if mk in MAJOR_CITIES:
        cname, clat, clon = MAJOR_CITIES[mk]
        _city_labels_data.append(dict(
            city=cname, lat=clat, lon=clon,
            market_key=mk,
            demand_gw=row["demand_avg_gw"],
            rev_b=row["annual_revenue_b"],
            margin_b=row["annual_margin_b"],
            wholesale=row["wholesale_MWh"],
            lcoe=row["best_lcoe_MWh"],
        ))
print(f"  City labels: {len(_city_labels_data)} markets matched to cities")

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

# City markers — small dots at each served city
if _city_labels_data:
    _city_lons_s = _shift_lon_arr(np.array([c["lon"] for c in _city_labels_data]))
    _city_lats = np.array([c["lat"] for c in _city_labels_data])
    ax_map.scatter(_city_lons_s, _city_lats,
                   s=30, c="#FFFFFF", edgecolor="#00F5FF", linewidth=0.8,
                   zorder=6, alpha=0.9)

# ── 12g. City name labels with WS & LCOE (simple text above each dot) ────────
for cd in _city_labels_data:
    cx = _shift_lon(cd["lon"])
    cy = cd["lat"]
    # City name (bold)
    ax_map.text(cx, cy + 4.5, cd["city"],
                fontsize=6.5, color="#FFFFFF", family="monospace",
                fontweight="bold", ha="center", va="bottom",
                zorder=8)
    # WS & LCOE line — bold labels, normal-weight values
    # Build as a list of (text, bold?) segments rendered via individual text calls
    _ws_val = f"${cd['wholesale']:.2f}"
    _lcoe_val = f"${cd['lcoe']:.2f}"
    _full = f"WS {_ws_val} | LCOE {_lcoe_val}"
    # Approximate character width in degrees at fontsize 5.5 on a 32-in/370° axis
    _cw = 370 / (32 * 0.96) * 0.048 * (5.5 / 6.0)  # ~0.60° per char
    _total_w = len(_full) * _cw
    _x0 = cx - _total_w / 2  # left edge for centered layout
    _segments = [
        ("WS ",       True),
        (_ws_val,     False),
        (" | ",       False),
        ("LCOE ",     True),
        (_lcoe_val,   False),
    ]
    _xc = _x0
    for _seg_text, _seg_bold in _segments:
        ax_map.text(_xc, cy + 2, _seg_text,
                    fontsize=5.5, color="#E2E8F0", family="monospace",
                    fontweight="bold" if _seg_bold else "normal",
                    ha="left", va="bottom", zorder=8)
        _xc += len(_seg_text) * _cw

# Map bounds and styling — Pacific-centered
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

# ── 12j. Save (backup existing map first) ─────────────────────────────────────
import shutil
world_map_path = OUTPUT_DIR / "world_lcoe_tam_analysis.png"
_backup_path = OUTPUT_DIR / "world_lcoe_tam_analysis_vents.png"
if world_map_path.exists() and not _backup_path.exists():
    shutil.copy2(world_map_path, _backup_path)
    print(f"  Backed up previous map → {_backup_path}")
fig3.savefig(world_map_path, dpi=180, bbox_inches="tight",
             facecolor=fig3.get_facecolor())
plt.close()
print(f"  Saved → {world_map_path}")

###############################################################################
# SECTION 12b: WORLD MAP — COASTLINE-ONLY LCOE HEATMAP
###############################################################################
print("\n" + "=" * 80)
print("SECTION 12b: GENERATING COASTLINE LCOE HEATMAP")
print("=" * 80)

# ── 12b-a. Identify reachable countries ─────────────────────────────────────
_valid_pairs_12b = pairs_df[
    pairs_df["lcoe_MWh"].notna() & np.isfinite(pairs_df["lcoe_MWh"])
].copy()
_reachable_names = set(_valid_pairs_12b["country_name"].unique())
_reachable_world = world[world["NAME"].isin(_reachable_names)].copy()
print(f"  Reachable countries: {len(_reachable_names)}")

# ── 12b-b. Filter & clip global coastline to reachable countries ────────────
print("  Filtering coastline to reachable countries...")
_reach_union = _reachable_world.geometry.unary_union.buffer(0.1)
_coast_mask = coastline_10m.intersects(_reach_union)
_reach_coast = coastline_10m[_coast_mask].copy()
_reach_coast = gpd.clip(_reach_coast, _reachable_world)
print(f"  Coastline segments in reachable countries: {len(_reach_coast)}")

# ── 12b-c. Sample coastline every 100 km ───────────────────────────────────
_WORLD_SAMPLE_KM = 100
print(f"  Sampling coastline every {_WORLD_SAMPLE_KM} km...")
_coast_proj = _reach_coast.to_crs("+proj=eck4 +datum=WGS84 +units=m")

_wc_points = []
_wc_seg_ids = []       # track which segment each point came from (for LineCollection)
_seg_counter = 0
for _seg_i, _line in enumerate(_coast_proj.geometry):
    if _line.is_empty:
        continue
    # Handle both LineString and MultiLineString from clip
    if _line.geom_type == "MultiLineString":
        _lines_iter = list(_line.geoms)
    else:
        _lines_iter = [_line]
    for _sub_line in _lines_iter:
        _len_m = _sub_line.length
        # Skip tiny clip artifacts (< 5 km in projected coords)
        if _len_m < 5000:
            continue
        _n_pts = max(1, int(_len_m / (_WORLD_SAMPLE_KM * 1000)))
        for _j in range(_n_pts + 1):
            _frac = _j / max(_n_pts, 1)
            _pt = _sub_line.interpolate(_frac, normalized=True)
            _wc_points.append(_pt)
            _wc_seg_ids.append(_seg_counter)
        _seg_counter += 1

_wc_gdf = gpd.GeoDataFrame(geometry=_wc_points, crs=_coast_proj.crs)
_wc_gdf["seg_id"] = _wc_seg_ids
_wc_gdf = _wc_gdf.to_crs("EPSG:4326")
print(f"  Generated {len(_wc_gdf)} coastline sample points ({_seg_counter} segments)")

# ── 12b-d. Assign country to each coastal point ────────────────────────────
print("  Assigning countries to coastal points...")
# Buffer country polygons slightly so coastal points (on polygon edge) match
_reach_buf = _reachable_world.copy()
_reach_buf["geometry"] = _reach_buf.geometry.buffer(0.05)
_wc_gdf = gpd.sjoin(
    _wc_gdf, _reach_buf[["NAME", "ISO_A3", "geometry"]],
    how="left", predicate="within"
)
_wc_gdf = _wc_gdf[~_wc_gdf.index.duplicated(keep="first")]
# Fallback: points that still have no country → nearest
_no_country = _wc_gdf["NAME"].isna()
if _no_country.sum() > 0:
    _rw_tree = STRtree(_reachable_world.geometry.values)
    for _idx in _wc_gdf[_no_country].index:
        _pt = _wc_gdf.loc[_idx, "geometry"]
        _nearest_i = _rw_tree.nearest(_pt)
        _wc_gdf.loc[_idx, "NAME"] = _reachable_world.iloc[_nearest_i]["NAME"]
        _wc_gdf.loc[_idx, "ISO_A3"] = _reachable_world.iloc[_nearest_i]["ISO_A3"]
_wc_gdf = _wc_gdf[_wc_gdf["NAME"].notna()].copy()
_wc_gdf.rename(columns={"NAME": "country_name"}, inplace=True)
print(f"  Points with country: {len(_wc_gdf)} across {_wc_gdf['country_name'].nunique()} countries")

# ── 12b-e. Compute LCOE at each coastal point ──────────────────────────────
print("  Computing LCOE for coastline points...")

# e1. Vectorized distance matrix: coast points → all vents
_wc_lons = _wc_gdf.geometry.x.values.astype(np.float64)
_wc_lats = _wc_gdf.geometry.y.values.astype(np.float64)
_v_lons = gdf_vents.geometry.x.values.astype(np.float64)
_v_lats = gdf_vents.geometry.y.values.astype(np.float64)

_wc_dist_mat = haversine_matrix(_wc_lons, _wc_lats, _v_lons, _v_lats)
_wc_best_idx = _wc_dist_mat.argmin(axis=1)
_wc_best_dist = _wc_dist_mat[np.arange(len(_wc_dist_mat)), _wc_best_idx]

_wc_gdf["best_vent_idx"]     = _wc_best_idx
_wc_gdf["best_vent_name"]    = gdf_vents["name_id"].values[_wc_best_idx]
_wc_gdf["best_vent_dist_km"] = _wc_best_dist

# e2. Wholesale price — pre-build country→price lookup from pairs_df
# For non-zoned, non-US countries: one price per country
_country_ws_12b = (
    _valid_pairs_12b[_valid_pairs_12b["wholesale_MWh"].notna()]
    .groupby("country_name")["wholesale_MWh"].first().to_dict()
)

# US BA assignment for US points
_wc_us = _wc_gdf["country_name"].str.contains("United States", na=False)
_wc_gdf["wholesale_MWh"] = np.nan
_wc_gdf["ba_code_12b"] = ""

if _wc_us.any():
    _us_pts = _wc_gdf[_wc_us].copy()
    _us_ba = gpd.sjoin(
        _us_pts[["geometry"]], ba_gdf[["BA_Abbrev", "geometry"]],
        how="left", predicate="within"
    )
    _us_ba = _us_ba[~_us_ba.index.duplicated(keep="first")]
    # Fallback for misses
    _no_ba_12b = _us_ba["BA_Abbrev"].isna()
    if _no_ba_12b.any():
        _ba_tree_12b = STRtree(ba_gdf.geometry.values)
        for _idx in _us_ba[_no_ba_12b].index:
            _pt = _us_ba.loc[_idx, "geometry"]
            _nearest_ba_i = _ba_tree_12b.nearest(_pt)
            _us_ba.loc[_idx, "BA_Abbrev"] = ba_gdf.iloc[_nearest_ba_i]["BA_Abbrev"]
    for _idx in _us_ba.index:
        _ba = _us_ba.loc[_idx, "BA_Abbrev"]
        _p, _s = get_wholesale_for_ba(_ba)
        _wc_gdf.loc[_idx, "wholesale_MWh"] = _p
        _wc_gdf.loc[_idx, "ba_code_12b"] = _ba

# Non-US: use country lookup, with zone refinement for zoned countries
for _idx in _wc_gdf[~_wc_us].index:
    _cn = str(_wc_gdf.loc[_idx, "country_name"])
    _cn_upper = _cn.upper()
    _clat = _wc_gdf.loc[_idx, "geometry"].y
    _clon = _wc_gdf.loc[_idx, "geometry"].x
    _p = np.nan

    # Try zone-level price for multi-zone countries
    if _cn_upper in REGIONAL_ZONES:
        _zcode, _zdict = assign_regional_zone(_cn_upper, _clat, _clon)
        if _zdict:
            _p = _zdict["wholesale_usd_mwh"]
    # Fall back to country-level from pairs_df
    if np.isnan(_p):
        _p = _country_ws_12b.get(_cn, np.nan)
    # Final fallback: full waterfall
    if np.isnan(_p):
        if _cn_upper in ember_ws.index:
            _p = ember_ws.loc[_cn_upper, "wholesale_usd_mwh"]
        elif _cn_upper in DIRECT_WHOLESALE:
            _p = DIRECT_WHOLESALE[_cn_upper][0]
    _wc_gdf.loc[_idx, "wholesale_MWh"] = _p

# e3. Plant size — pre-compute per country (US: per BA)
_country_size_12b = {}
for _cn in _wc_gdf["country_name"].unique():
    _is_us = "United States" in str(_cn)
    if not _is_us:
        _cn_upper = str(_cn).upper()
        # Try to find best zone for demand (use country-level as simpler default)
        _dmw = get_grid_demand_mw("", _cn, False, ba_demand_map)
        _country_size_12b[_cn] = select_plant_size(_dmw)

_wc_gdf["plant_size"] = ""
# Non-US: country-level sizing
for _cn, _sz in _country_size_12b.items():
    _mask = _wc_gdf["country_name"] == _cn
    _wc_gdf.loc[_mask, "plant_size"] = _sz

# US: BA-level sizing
if _wc_us.any():
    for _idx in _wc_gdf[_wc_us].index:
        _ba = _wc_gdf.loc[_idx, "ba_code_12b"]
        _dmw = get_grid_demand_mw(_ba, "United States of America", True, ba_demand_map)
        _wc_gdf.loc[_idx, "plant_size"] = select_plant_size(_dmw)

# e4. Compute LCOE for each coastal point
_wc_lcoes = []
for _idx in _wc_gdf.index:
    _d = _wc_gdf.loc[_idx, "best_vent_dist_km"]
    _sz = _wc_gdf.loc[_idx, "plant_size"]
    if _d <= 0 or np.isnan(_d) or _d > MAX_CABLE_DISTANCE_KM or not _sz:
        _wc_lcoes.append(np.inf)
        continue
    _lcoe, _loss, _net, _gross = compute_lcoe_and_cable_loss(_d, _sz)
    _wc_lcoes.append(_lcoe)

_wc_gdf["lcoe_MWh"] = _wc_lcoes
_wc_gdf["cost_advantage"] = _wc_gdf["wholesale_MWh"] - _wc_gdf["lcoe_MWh"]

# e5. Filter to finite LCOE
_wc_valid = _wc_gdf[np.isfinite(_wc_gdf["lcoe_MWh"])].copy()
print(f"  Coastline points with valid LCOE: {len(_wc_valid)} "
      f"(range ${_wc_valid['lcoe_MWh'].min():.0f}–${_wc_valid['lcoe_MWh'].max():.0f}/MWh)")
print(f"  Points ≤ $200/MWh: {(_wc_valid['lcoe_MWh'] <= 200).sum()}")

# ── 12b-f. Select 10-20 major coastal cities ───────────────────────────────
CANDIDATE_COASTAL_CITIES = [
    # East Asia
    ("Tokyo",          35.68,  139.69, "Japan"),
    ("Shanghai",       31.23,  121.47, "China"),
    ("Seoul",          37.57,  126.98, "South Korea"),
    ("Taipei",         25.03,  121.57, "Taiwan"),
    ("Fukuoka",        33.59,  130.40, "Japan"),
    ("Hong Kong",      22.32,  114.17, "China"),
    ("Busan",          35.18,  129.08, "South Korea"),
    # Southeast Asia / Oceania
    ("Manila",         14.60,  120.98, "Philippines"),
    ("Auckland",     -36.85,   174.76, "New Zealand"),
    # Europe
    ("Reykjavik",      64.15,  -21.94, "Iceland"),
    ("Athens",         37.98,   23.73, "Greece"),
    ("Istanbul",       41.01,   28.98, "Turkey"),
    # Americas — Seattle, SF, Honolulu for US
    ("San Francisco",  37.77, -122.42, "United States of America"),
    ("Seattle",        47.61, -122.33, "United States of America"),
    ("Honolulu",       21.31, -157.86, "United States of America"),
    ("Vancouver",      49.28, -123.12, "Canada"),
    # Additional strategic
    ("Christchurch",  -43.53,  172.64, "New Zealand"),
]

# For each candidate, find nearest valid coastline point
_wc_valid_lons = _wc_valid.geometry.x.values.astype(np.float64)
_wc_valid_lats = _wc_valid.geometry.y.values.astype(np.float64)

_city_results = []
_seen_cities = set()
for _cname, _clat, _clon, _ccountry in CANDIDATE_COASTAL_CITIES:
    if _cname in _seen_cities:
        continue
    _seen_cities.add(_cname)
    if len(_wc_valid_lons) == 0:
        continue
    _d = haversine_matrix(
        np.array([_clon]), np.array([_clat]),
        _wc_valid_lons, _wc_valid_lats
    )[0]
    _near_i = _d.argmin()
    _near_dist = _d[_near_i]
    if _near_dist > 250:
        continue
    _city_lcoe = _wc_valid.iloc[_near_i]["lcoe_MWh"]
    _city_ws = _wc_valid.iloc[_near_i].get("wholesale_MWh", np.nan)
    _city_results.append({
        "city": _cname, "lat": _clat, "lon": _clon,
        "country": _ccountry,
        "lcoe": _city_lcoe,
        "wholesale": _city_ws if pd.notna(_city_ws) else np.nan,
        "coast_dist_km": _near_dist,
    })

_city_df = pd.DataFrame(_city_results)
if len(_city_df):
    _must_keep = {"Seattle", "San Francisco", "Honolulu"}
    _kept = _city_df[_city_df["city"].isin(_must_keep)]
    _rest = _city_df[
        (~_city_df["city"].isin(_must_keep)) & (_city_df["lcoe"] <= 200)
    ]
    _rest = _rest.sort_values("lcoe")
    _n_remaining = max(0, 17 - len(_kept))
    _selected_cities = pd.concat([_kept, _rest.head(_n_remaining)]).reset_index(drop=True)
    _selected_cities = _selected_cities.drop_duplicates(subset="city", keep="first")
else:
    _selected_cities = pd.DataFrame(columns=["city", "lat", "lon", "country",
                                              "lcoe", "wholesale"])

print(f"  Selected {len(_selected_cities)} coastal cities:")
for _, _c in _selected_cities.iterrows():
    print(f"    {_c['city']:20s}  LCOE ${_c['lcoe']:.0f}  WS ${_c['wholesale']:.0f}" if pd.notna(_c['wholesale'])
          else f"    {_c['city']:20s}  LCOE ${_c['lcoe']:.0f}  WS —")

# ── 12b-g. Render the map ──────────────────────────────────────────────────
print("  Rendering coastline LCOE map (v2 — modern)...")

# ── 12b-g0. Load tectonic plate boundaries (PB2002) ──────────────────────
print("  Loading tectonic plate boundaries (PB2002)...")
from matplotlib.collections import LineCollection as _LC12b
_pb2002_url = ("https://raw.githubusercontent.com/fraxen/tectonicplates/"
               "master/GeoJSON/PB2002_boundaries.json")
try:
    _plates_gdf = gpd.read_file(_pb2002_url)
    print(f"  Loaded {len(_plates_gdf)} plate boundary segments")
except Exception as _pe:
    print(f"  WARNING: Could not load plate boundaries: {_pe}")
    _plates_gdf = gpd.GeoDataFrame()

# ── 12b-g1. Set up figure with modern styling ────────────────────────────
_BG      = "#060B1A"   # deeper navy-black
_LAND    = "#111827"    # dark charcoal for land
_BORDER  = "#1E293B"   # subtle country borders
_OCEAN   = "#0B1120"   # slightly lighter navy for ocean feel (via bg)
_TEXT    = "#E2E8F0"
_MUTED   = "#94A3B8"
_ACCENT  = "#00F5FF"   # cyan accent
_GRID    = "#0F172A"   # ultra-subtle graticule

fig_cl = plt.figure(figsize=(32, 16))
fig_cl.patch.set_facecolor(_BG)

ax_cl = fig_cl.add_axes([0.03, 0.08, 0.94, 0.84])
ax_cl.set_facecolor(_BG)

# ── 12b-g2. Subtle graticule (lat/lon grid) ──────────────────────────────
for _glat in range(-60, 80, 30):
    ax_cl.axhline(_glat, color=_GRID, linewidth=0.3, alpha=0.5, zorder=0)
for _glon in range(-180, 181, 60):
    _glon_s = _shift_lon(_glon)
    ax_cl.axvline(_glon_s, color=_GRID, linewidth=0.3, alpha=0.5, zorder=0)

# ── 12b-g3. Base map — all countries in dark charcoal ─────────────────────
_world_shifted.plot(ax=ax_cl, color=_LAND, edgecolor=_BORDER, linewidth=0.25,
                    zorder=1)

# ── 12b-g4. Tectonic plate boundaries ────────────────────────────────────
if len(_plates_gdf):
    _fault_segs = []
    _fault_sub_segs = []   # subduction zones get different style
    for _, _prow in _plates_gdf.iterrows():
        _pgeom = _prow.geometry
        if _pgeom is None or _pgeom.is_empty:
            continue
        _is_sub = str(_prow.get("Type", "")).lower() == "subduction"
        _geom_list = list(_pgeom.geoms) if _pgeom.geom_type == "MultiLineString" else [_pgeom]
        for _pline in _geom_list:
            _coords = list(_pline.coords)
            _shifted_coords = [(_shift_lon(x), y) for x, y in _coords]
            # Split at wrapping discontinuities (jumps > 300°)
            _sub_segs = []
            _cur_seg = [_shifted_coords[0]]
            for _k in range(1, len(_shifted_coords)):
                if abs(_shifted_coords[_k][0] - _shifted_coords[_k-1][0]) > 300:
                    if len(_cur_seg) >= 2:
                        _sub_segs.append(_cur_seg)
                    _cur_seg = [_shifted_coords[_k]]
                else:
                    _cur_seg.append(_shifted_coords[_k])
            if len(_cur_seg) >= 2:
                _sub_segs.append(_cur_seg)
            if _is_sub:
                _fault_sub_segs.extend(_sub_segs)
            else:
                _fault_segs.extend(_sub_segs)
    # Divergent / transform boundaries — bold, clearly visible
    if _fault_segs:
        _lc_fault = _LC12b(_fault_segs, linewidths=0.9, colors="#DC2626",
                           alpha=0.55, linestyle="solid", zorder=1.5)
        ax_cl.add_collection(_lc_fault)
    # Subduction boundaries — thicker, dashed
    if _fault_sub_segs:
        _lc_sub = _LC12b(_fault_sub_segs, linewidths=1.2, colors="#EF4444",
                         alpha=0.6, linestyle=(0, (4, 3)), zorder=1.5)
        ax_cl.add_collection(_lc_sub)
    print(f"  Plotted {len(_fault_segs)} divergent/transform + "
          f"{len(_fault_sub_segs)} subduction boundary segments")

# ── 12b-g5. Coastline LCOE scatter with glow effect ─────────────────────
_cl_lcoes_arr = _wc_valid["lcoe_MWh"].values
_vmin_cl = np.nanpercentile(_cl_lcoes_arr, 2)
_vmax_cl = np.nanpercentile(_cl_lcoes_arr, 95)
if _vmax_cl - _vmin_cl < 10:
    _vmax_cl = _vmin_cl + 10

_cl_lons_shifted = _shift_lon_arr(_wc_valid.geometry.x.values)
_cl_lats_plot = _wc_valid.geometry.y.values

# LCOE colormap — orange (low/favorable) → blue (high/unfavorable)
_lcoe_coast_cmap = LinearSegmentedColormap.from_list(
    "lcoe_coast_v2",
    ["#F97316", "#FDBA74", "#FDE68A", "#93C5FD", "#3B82F6"],
    N=256
)

# Layer 1: large translucent glow halo
ax_cl.scatter(
    _cl_lons_shifted, _cl_lats_plot,
    c=_cl_lcoes_arr, cmap=_lcoe_coast_cmap,
    vmin=_vmin_cl, vmax=_vmax_cl,
    s=50, edgecolor="none", alpha=0.15, zorder=2
)
# Layer 2: medium glow
ax_cl.scatter(
    _cl_lons_shifted, _cl_lats_plot,
    c=_cl_lcoes_arr, cmap=_lcoe_coast_cmap,
    vmin=_vmin_cl, vmax=_vmax_cl,
    s=24, edgecolor="none", alpha=0.35, zorder=2.5
)
# Layer 3: crisp opaque core
ax_cl.scatter(
    _cl_lons_shifted, _cl_lats_plot,
    c=_cl_lcoes_arr, cmap=_lcoe_coast_cmap,
    vmin=_vmin_cl, vmax=_vmax_cl,
    s=8, edgecolor="none", alpha=0.95, zorder=3
)

# ── 12b-g6. City markers and labels (modern pill style) ──────────────────
if len(_selected_cities):
    _city_xs = _shift_lon_arr(np.array(_selected_cities["lon"].values, dtype=float))
    _city_ys = np.array(_selected_cities["lat"].values, dtype=float)

    # City dot: outer glow + inner bright
    ax_cl.scatter(_city_xs, _city_ys, s=100, c=_ACCENT, edgecolor="none",
                  alpha=0.15, zorder=5)
    ax_cl.scatter(_city_xs, _city_ys, s=28, c="#FFFFFF", edgecolor=_ACCENT,
                  linewidth=0.8, zorder=6, alpha=0.95)

    # Label offsets — hand-tuned to avoid overlaps on Pacific-centered map
    _LABEL_OFFSETS = {
        "Tokyo":          ( 5.0,  3.0),
        "Shanghai":       ( 5.0, -4.0),
        "Seoul":          ( 4.5,  3.5),
        "Taipei":         ( 5.0, -3.5),
        "Fukuoka":        (-7.0, -2.5),
        "Hong Kong":      (-8.0, -2.5),
        "Busan":          ( 5.0, -2.0),
        "Manila":         ( 5.0, -3.5),
        "Auckland":       ( 4.0,  3.5),
        "Reykjavik":      ( 5.0,  3.0),
        "Athens":         ( 4.0,  3.5),
        "Istanbul":       ( 5.0,  3.5),
        "San Francisco":  (-10.0, -3.0),
        "Seattle":        (-8.0,  4.0),
        "Honolulu":       ( 5.0, -3.5),
        "Vancouver":      ( 5.0,  3.5),
        "Christchurch":   ( 4.5, -3.5),
    }

    for _, _cd in _selected_cities.iterrows():
        _cx = float(_shift_lon(_cd["lon"]))
        _cy = float(_cd["lat"])
        _dx, _dy = _LABEL_OFFSETS.get(_cd["city"], (5.0, 3.5))
        _lx = _cx + _dx
        _ly = _cy + _dy

        # Connector line from dot to label
        ax_cl.plot([_cx, _lx], [_cy, _ly], color=_ACCENT, linewidth=0.4,
                   alpha=0.5, zorder=5, solid_capstyle="round")

        # City name
        _ws_str = f"${_cd['wholesale']:.0f}" if pd.notna(_cd['wholesale']) else "—"
        _lcoe_str = f"${_cd['lcoe']:.0f}/MWh"
        _label_line = f"{_cd['city']}  ·  LCOE {_lcoe_str}"

        ax_cl.text(
            _lx, _ly, _cd["city"],
            fontsize=8.0, color="#FFFFFF", fontweight="bold",
            family="sans-serif", ha="left" if _dx > 0 else "right",
            va="bottom", zorder=8,
            path_effects=[
                matplotlib.patheffects.withStroke(linewidth=3.0, foreground=_BG)
            ]
        )
        # LCOE value below city name
        ax_cl.text(
            _lx, _ly - 2.5, f"LCOE {_lcoe_str}",
            fontsize=6.5, color=_ACCENT, fontweight="normal",
            family="sans-serif", ha="left" if _dx > 0 else "right",
            va="top", zorder=8, alpha=0.9,
            path_effects=[
                matplotlib.patheffects.withStroke(linewidth=2.5, foreground=_BG)
            ]
        )

# ── 12b-g7. Map bounds, spines, title ────────────────────────────────────
ax_cl.set_xlim(-185, 185)
ax_cl.set_ylim(-72, 78)
ax_cl.set_xticks([])
ax_cl.set_yticks([])
for _sp in ax_cl.spines.values():
    _sp.set_visible(False)

# Title — clean sans-serif
ax_cl.text(
    0.5, 1.04, "GLOBAL COASTLINE LCOE",
    transform=ax_cl.transAxes,
    fontsize=22, fontweight="bold", color=_TEXT,
    family="sans-serif", ha="center", va="bottom",
    path_effects=[matplotlib.patheffects.withStroke(linewidth=3, foreground=_BG)]
)
ax_cl.text(
    0.5, 1.005, "Offshore Geothermal Energy  ·  Endurance Energy",
    transform=ax_cl.transAxes,
    fontsize=10, fontweight="normal", color=_MUTED,
    family="sans-serif", ha="center", va="bottom"
)

# ── 12b-g8. Colorbar (modern horizontal, rounded) ────────────────────────
_ax_cbar_cl = fig_cl.add_axes([0.30, 0.035, 0.40, 0.012])
_sm_cl = plt.cm.ScalarMappable(
    cmap=_lcoe_coast_cmap, norm=plt.Normalize(vmin=_vmin_cl, vmax=_vmax_cl))
_sm_cl.set_array([])
_cb_cl = fig_cl.colorbar(_sm_cl, cax=_ax_cbar_cl, orientation="horizontal")
_cb_cl.ax.tick_params(colors=_MUTED, labelsize=9, length=3, width=0.5)
_cb_cl.outline.set_edgecolor("#334155")
_cb_cl.outline.set_linewidth(0.5)
_cb_cl.set_label("Coastline LCOE ($/MWh)",
                 color=_TEXT, fontsize=11, fontweight="600",
                 family="sans-serif", labelpad=4)

# ── 12b-g9. Legend for fault lines ────────────────────────────────────────
from matplotlib.lines import Line2D as _Line2D
_legend_handles = [
    _Line2D([0], [0], color="#DC2626", linewidth=1.2, alpha=0.7,
            label="Tectonic plate boundary"),
    _Line2D([0], [0], color="#EF4444", linewidth=1.5, alpha=0.7,
            linestyle=(0, (4, 3)), label="Subduction zone"),
]
_leg = ax_cl.legend(
    handles=_legend_handles, loc="lower left",
    fontsize=7, frameon=True, fancybox=True,
    facecolor=_BG, edgecolor="#334155",
    labelcolor=_MUTED, framealpha=0.9,
    borderpad=0.6, handlelength=2.5
)

# ── 12b-g10. Summary stats (bottom-right, minimal) ───────────────────────
_n_cl_pts = len(_wc_valid)
_n_cl_countries = _wc_valid["country_name"].nunique()
_cl_summary = (
    f"{_n_cl_pts:,} points  ·  {_n_cl_countries} countries  ·  "
    f"${_wc_valid['lcoe_MWh'].min():.0f}–"
    f"${_wc_valid['lcoe_MWh'].max():.0f}/MWh  ·  "
    f"100 km sampling"
)
ax_cl.text(0.99, 0.005, _cl_summary, transform=ax_cl.transAxes,
           fontsize=6.5, color="#64748B", family="sans-serif",
           ha="right", va="bottom", alpha=0.8)

# ── 12b-h. Save outputs ────────────────────────────────────────────────────
_cl_map_path = OUTPUT_DIR / "world_coastline_lcoe_heatmap.png"
fig_cl.savefig(_cl_map_path, dpi=180, bbox_inches="tight",
               facecolor=fig_cl.get_facecolor())
plt.close()
print(f"  Saved → {_cl_map_path}")

# Save coastline data as CSV
_wc_export = _wc_valid.drop(columns=["geometry", "index_right", "lon_s", "lat_s"],
                            errors="ignore").copy()
_wc_export["lon"] = _wc_valid.geometry.x
_wc_export["lat"] = _wc_valid.geometry.y
_wc_export.to_csv(OUTPUT_DIR / "world_coastline_lcoe_points.csv", index=False)
print(f"  Saved → {OUTPUT_DIR / 'world_coastline_lcoe_points.csv'}")

###############################################################################
# SECTION 12c: COUNTRY SUMMARY TABLE — WS Price, Best LCOE, Margin, Source
###############################################################################
print("\n" + "=" * 80)
print("SECTION 12c: COUNTRY WHOLESALE / LCOE / MARGIN SUMMARY TABLE")
print("=" * 80)

# Build from pairs_df — one row per country showing best economics
_valid_pairs_12c = pairs_df[
    pairs_df["lcoe_MWh"].notna() & np.isfinite(pairs_df["lcoe_MWh"])
].copy()

# For each country, compute: avg WS price, best (min) LCOE, best margin,
# and the WS price methodology used.
_country_groups = _valid_pairs_12c.groupby("country_name")

_country_rows = []
for _cn, _grp in _country_groups:
    # Average wholesale price across all pairs for this country
    _ws_vals = _grp["wholesale_MWh"].dropna()
    _avg_ws = _ws_vals.mean() if len(_ws_vals) else np.nan

    # Best (minimum) LCOE
    _best_lcoe = _grp["lcoe_MWh"].min()

    # Best margin (max cost_advantage = WS − LCOE)
    _margins = _grp["cost_advantage"].dropna()
    _best_margin = _margins.max() if len(_margins) else np.nan

    # ── Demand (TWh) — zone-aware to avoid over-counting ─────────────
    _cn_upper = str(_cn).upper()
    _is_us = "United States" in str(_cn)
    _demand_twh = 0.0
    _demand_note = ""

    if _is_us:
        # US: sum baseload demand from distinct BAs in valid pairs
        _us_bas = _grp["ba_code"].dropna().unique()
        _ba_twh = 0.0
        for _ba in _us_bas:
            _bl_mwh = ba_demand_map.get(_ba)
            if _bl_mwh is not None and not np.isnan(_bl_mwh):
                _ba_twh += _bl_mwh / 1e6   # MWh → TWh (already baseload)
        _demand_twh = _ba_twh
        _demand_note = f"{len(_us_bas)} BAs"
    elif _cn_upper in REGIONAL_ZONES:
        # Zoned country: sum consumption_twh ONLY for zones present in pairs
        _zone_codes_present = set(
            _grp["zone_code"].dropna().unique()
        )
        _zone_twh = 0.0
        _zone_names_used = []
        for _zd in REGIONAL_ZONES[_cn_upper]:
            if _zd["code"] in _zone_codes_present:
                _zone_twh += _zd.get("consumption_twh", 0.0)
                _zone_names_used.append(_zd["code"])
        # Apply baseload factor to get baseload demand
        _demand_twh = _zone_twh * BASELOAD_FACTOR
        _demand_note = ", ".join(_zone_names_used) if _zone_names_used else ""
    else:
        # Non-zoned country: full national consumption × baseload factor
        _total_twh = COUNTRY_CONSUMPTION_TWH.get(_cn_upper, 0)
        _demand_twh = _total_twh * BASELOAD_FACTOR
        _demand_note = "national"

    # Convert to GW for display alongside TWh
    _demand_gw = _demand_twh * 1e3 / 8760 if _demand_twh > 0 else 0.0

    # WS source methodology — get the most common source for this country
    _sources = _grp["wholesale_source"].dropna()
    if len(_sources):
        _src_raw = _sources.mode().iloc[0] if len(_sources.mode()) else _sources.iloc[0]
        # Clean up the source string for display
        _src_display = str(_src_raw)
        # Simplify long source strings while keeping methodology clear
        if _src_display.startswith("regional ("):
            _methodology = "Regional Zone"
            _detail = _src_display[10:].rstrip(")")
        elif _src_display.startswith("direct ("):
            _methodology = "Direct Research"
            _detail = _src_display[8:].rstrip(")")
        elif _src_display == "ember":
            _methodology = "EMBER Exchange"
            _detail = "EU day-ahead auction price"
        elif _src_display == "google_ws":
            _methodology = "Google WS Estimate"
            _detail = "WholesaleEstimates.csv grid-class ratio"
        elif _src_display.startswith("globpetro"):
            _methodology = "GlobalPetro Retail"
            _detail = f"Retail price × {_src_display.split('×')[-1] if '×' in _src_display else '0.45'}"
        elif "861-retail" in _src_display:
            _methodology = "EIA-861 Retail"
            _detail = _src_display
        elif _src_display and _src_display != "None":
            # US BA hub names
            _methodology = "ICE Hub VWAP"
            _detail = _src_display
        else:
            _methodology = "—"
            _detail = "—"
    else:
        _methodology = "—"
        _detail = "—"

    # Number of vents that can reach this country
    _n_vents = _grp["vent_idx"].nunique()

    _country_rows.append({
        "Country": _cn,
        "Demand (TWh)": round(_demand_twh, 1) if _demand_twh > 0 else None,
        "Demand (GW)": round(_demand_gw, 1) if _demand_gw > 0 else None,
        "Demand Scope": _demand_note,
        "Avg WS ($/MWh)": round(_avg_ws, 1) if pd.notna(_avg_ws) else None,
        "Best LCOE ($/MWh)": round(_best_lcoe, 1),
        "Best Margin ($/MWh)": round(_best_margin, 1) if pd.notna(_best_margin) else None,
        "Margin %": round(_best_margin / _avg_ws * 100, 0) if pd.notna(_best_margin) and pd.notna(_avg_ws) and _avg_ws > 0 else None,
        "# Vents": _n_vents,
        "WS Methodology": _methodology,
        "WS Source Detail": _detail,
    })

_country_table = pd.DataFrame(_country_rows)
_country_table = _country_table.sort_values("Best LCOE ($/MWh)").reset_index(drop=True)

# Print formatted table
print(f"\n  {'Country':<28s} {'Demand':>9s} {'Avg GW':>7s} {'Avg WS':>8s} {'LCOE':>8s} "
      f"{'Margin':>8s} {'Margin%':>8s} {'Vents':>5s}  {'Demand Scope':<28s} {'WS Methodology'}")
print("  " + "─" * 155)
for _, _r in _country_table.iterrows():
    _dem_s = f"{_r['Demand (TWh)']:.0f}" if pd.notna(_r["Demand (TWh)"]) else "—"
    _gw_s = f"{_r['Demand (GW)']:.0f}" if pd.notna(_r["Demand (GW)"]) else "—"
    _ws_s = f"${_r['Avg WS ($/MWh)']:.0f}" if pd.notna(_r["Avg WS ($/MWh)"]) else "—"
    _lcoe_s = f"${_r['Best LCOE ($/MWh)']:.0f}"
    _mg_s = f"${_r['Best Margin ($/MWh)']:.0f}" if pd.notna(_r["Best Margin ($/MWh)"]) else "—"
    _pct_s = f"{_r['Margin %']:.0f}%" if pd.notna(_r["Margin %"]) else "—"
    print(f"  {_r['Country']:<28s} {_dem_s:>9s} {_gw_s:>7s} {_ws_s:>8s} {_lcoe_s:>8s} "
          f"{_mg_s:>8s} {_pct_s:>8s} {_r['# Vents']:>5d}  {_r['Demand Scope']:<28s} "
          f"{_r['WS Methodology']}: {_r['WS Source Detail']}")

# Save to CSV
_country_table_path = OUTPUT_DIR / "country_ws_lcoe_margin_summary.csv"
_country_table.to_csv(_country_table_path, index=False)
print(f"\n  Saved → {_country_table_path}")

# Also render as a styled figure (PNG table)
print("  Rendering country summary table image...")
_n_rows = len(_country_table)
_fig_h = max(8, 0.32 * _n_rows + 2.5)
fig_tbl, ax_tbl = plt.subplots(figsize=(28, _fig_h))
fig_tbl.patch.set_facecolor("#060B1A")
ax_tbl.set_facecolor("#060B1A")
ax_tbl.axis("off")

# Table columns for the image (subset for readability)
_tbl_cols = ["Country", "Demand (TWh)", "Demand (GW)", "Demand Scope",
             "Avg WS ($/MWh)", "Best LCOE ($/MWh)",
             "Best Margin ($/MWh)", "# Vents", "WS Methodology", "WS Source Detail"]
_tbl_data = _country_table[_tbl_cols].copy()
# Format numeric columns
_tbl_data["Demand (TWh)"] = _tbl_data["Demand (TWh)"].apply(
    lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
_tbl_data["Demand (GW)"] = _tbl_data["Demand (GW)"].apply(
    lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
_tbl_data["Avg WS ($/MWh)"] = _tbl_data["Avg WS ($/MWh)"].apply(
    lambda x: f"${x:.0f}" if pd.notna(x) else "—")
_tbl_data["Best LCOE ($/MWh)"] = _tbl_data["Best LCOE ($/MWh)"].apply(
    lambda x: f"${x:.0f}" if pd.notna(x) else "—")
_tbl_data["Best Margin ($/MWh)"] = _tbl_data["Best Margin ($/MWh)"].apply(
    lambda x: f"${x:.0f}" if pd.notna(x) else "—")
_tbl_data["# Vents"] = _tbl_data["# Vents"].astype(str)

# Rename for cleaner headers
_tbl_data.columns = ["Country", "Demand\n(TWh)", "Demand\n(GW)", "Demand\nScope",
                      "Avg WS\n($/MWh)", "Best LCOE\n($/MWh)",
                      "Best Margin\n($/MWh)", "Reachable\nVents",
                      "WS Price\nMethodology", "Source Detail"]

_tbl = ax_tbl.table(
    cellText=_tbl_data.values,
    colLabels=_tbl_data.columns,
    cellLoc="center",
    loc="center",
)
_tbl.auto_set_font_size(False)
_tbl.set_fontsize(7.5)
_tbl.scale(1.0, 1.45)

# Style the table
# Column indices: 0=Country, 1=Demand TWh, 2=Demand GW, 3=Demand Scope,
#   4=Avg WS, 5=Best LCOE, 6=Best Margin, 7=Vents, 8=Methodology, 9=Source Detail
for (_row, _col), _cell in _tbl.get_celld().items():
    _cell.set_edgecolor("#1E293B")
    _cell.set_linewidth(0.5)
    if _row == 0:
        # Header row
        _cell.set_facecolor("#1E293B")
        _cell.set_text_props(color="#E2E8F0", fontweight="bold",
                             fontfamily="sans-serif", fontsize=7.5)
        _cell.set_height(0.06)
    else:
        # Data rows — alternate shading
        _cell.set_facecolor("#0F172A" if _row % 2 == 0 else "#111827")
        _cell.set_text_props(color="#CBD5E1", fontfamily="sans-serif",
                             fontsize=7)
        # Color-code the margin column (col 6)
        if _col == 6:
            _val_str = str(_tbl_data.iloc[_row - 1, 6])
            if _val_str != "—":
                _val = float(_val_str.replace("$", ""))
                if _val > 0:
                    _cell.set_text_props(color="#34D399")  # green for positive
                else:
                    _cell.set_text_props(color="#F87171")  # red for negative
        # Left-align country name, demand scope, and source detail
        if _col in (0, 3, 8, 9):
            _cell.set_text_props(ha="left")
            _cell._loc = "left"
    # Column widths
    if _col == 9:        # Source Detail — widest
        _cell.set_width(0.22)
    elif _col == 8:      # Methodology
        _cell.set_width(0.10)
    elif _col == 0:      # Country
        _cell.set_width(0.12)
    elif _col == 3:      # Demand Scope
        _cell.set_width(0.12)
    elif _col in (1, 2): # Demand TWh / GW
        _cell.set_width(0.055)
    elif _col == 7:      # Vents
        _cell.set_width(0.05)

# Title
ax_tbl.set_title(
    "COUNTRY SUMMARY — Wholesale Price, LCOE & Margin by Country",
    fontsize=14, fontweight="bold", color="#E2E8F0",
    family="sans-serif", pad=20, y=1.0
)
# Subtitle
ax_tbl.text(0.5, 1.0, "Sorted by Best LCOE  ·  Endurance Energy",
            transform=ax_tbl.transAxes, fontsize=9, color="#94A3B8",
            family="sans-serif", ha="center", va="top")

_tbl_path = OUTPUT_DIR / "country_ws_lcoe_margin_table.png"
fig_tbl.savefig(_tbl_path, dpi=180, bbox_inches="tight",
                facecolor=fig_tbl.get_facecolor(), pad_inches=0.3)
plt.close()
print(f"  Saved → {_tbl_path}")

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
_globe_unprof = _globe_vents[_globe_vents["cost_advantage"] <= 0].copy()  # kept for stats only

# ── 13b. Country choropleth data (best LCOE per country) ─────────────────────
_country_lcoe_df = pd.DataFrame([
    {"iso3": k, "best_lcoe": v}
    for k, v in _valid_pairs.groupby("country_iso3")["lcoe_MWh"].min().items()
    if pd.notna(v)
])

# ── 13d. Build the globe figure ──────────────────────────────────────────────
fig_globe = go.Figure()

# Country choropleth — dim base fill (matches 2D map's alpha=0.15 base layer)
_globe_colorscale = [[i / 50, to_hex(lcoe_cmap_c(i / 50))] for i in range(51)]
if len(_country_lcoe_df):
    fig_globe.add_trace(go.Choropleth(
        locations=_country_lcoe_df["iso3"],
        z=_country_lcoe_df["best_lcoe"],
        colorscale=_globe_colorscale,
        zmin=35, zmax=200,
        marker_line_color="#1E293B",
        marker_line_width=0.5,
        marker_opacity=0.15,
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

# Coverage gradient overlay — reuse the grid from Section 12c2
# Recover original (un-shifted) lon/lat using the idx column
if len(_inside):
    _globe_grid_lons = _flat_lon[_inside["idx"].values]
    _globe_grid_lats = _flat_lat[_inside["idx"].values]
    _globe_grid_lcoe = _inside["best_lcoe"].values
    _globe_grid_intensity = _inside["intensity"].values

    # Convert LCOE → rgba() strings with opacity modulated by distance intensity
    _g_norm = np.clip((_globe_grid_lcoe - 35) / (200 - 35), 0, 1)
    _g_rgba = lcoe_cmap_c(_g_norm)  # Nx4 array, values 0-1
    _g_opacity = np.clip(_globe_grid_intensity * 0.85 + 0.05, 0.05, 0.90)
    _g_colors = [
        f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{a:.2f})"
        for (r, g, b, _), a in zip(_g_rgba, _g_opacity)
    ]

    fig_globe.add_trace(go.Scattergeo(
        lon=_globe_grid_lons,
        lat=_globe_grid_lats,
        mode="markers",
        marker=dict(
            size=4,
            color=_g_colors,
            line=dict(width=0),
        ),
        hoverinfo="skip",
        showlegend=False,
    ))
    print(f"  Globe coverage grid: {len(_globe_grid_lons)} points")

# Major cities served — markers with text labels
if _city_labels_data:
    _gc_lons = [c["lon"] for c in _city_labels_data]
    _gc_lats = [c["lat"] for c in _city_labels_data]
    # Simple labels (zoomed-out default) vs detailed labels (shown on click-zoom)
    _gc_labels_simple = [c["city"] for c in _city_labels_data]
    _gc_labels_detail = [
        f"{c['city']}<br>"
        f"<b>WS</b> ${c['wholesale']:.2f}/MWh<br>"
        f"<b>LCOE</b> ${c['lcoe']:.2f}/MWh<br>"
        f"Rev ${c['rev_b']:.1f}B/yr | {c['demand_gw']:.0f} GW"
        for c in _city_labels_data
    ]

    fig_globe.add_trace(go.Scattergeo(
        lon=_gc_lons,
        lat=_gc_lats,
        mode="markers+text",
        marker=dict(
            size=8,
            color="#00F5FF",
            line=dict(width=1, color="white"),
            opacity=0.9,
        ),
        text=_gc_labels_simple,
        textposition="top center",
        textfont=dict(color="#FFFFFF", size=9, family="monospace"),
        name="Cities served",
        hovertemplate=(
            "<b>%{customdata[5]}</b><br>"
            "<b>WS:</b> $%{customdata[2]:.2f}/MWh<br>"
            "<b>LCOE:</b> $%{customdata[3]:.2f}/MWh<br>"
            "Revenue: $%{customdata[0]:.1f}B/yr<br>"
            "Demand: %{customdata[1]:.0f} GW<br>"
            "Market: %{customdata[4]}<br>"
            "<extra></extra>"
        ),
        customdata=[[c["rev_b"], c["demand_gw"], c["wholesale"], c["lcoe"],
                     c["market_key"], c["city"]] for c in _city_labels_data],
    ))

    # City trace index (always the last trace added)
    _city_trace_idx = len(fig_globe.data) - 1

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

# ── 13f. Build click-to-zoom post_script and save interactive HTML ────────────
# JavaScript template — uses __PLACEHOLDER__ for Python values, {plot_id} for Plotly
_post_script_template = """
(function() {
  var plotDiv = document.getElementById('{plot_id}');
  var cityTraceIdx = __CITY_TRACE_IDX__;
  var simpleLabels = __SIMPLE_LABELS__;
  var detailLabels = __DETAIL_LABELS__;
  var defaultLon = __DEFAULT_LON__;
  var defaultLat = __DEFAULT_LAT__;
  var defaultScale = 1.0;
  var zoomScale = 3.5;
  var isZoomed = false;
  var isAnimating = false;

  /* ── Reset Button ── */
  plotDiv.style.position = 'relative';
  var btnWrap = document.createElement('div');
  btnWrap.style.cssText = 'position:absolute;top:70px;right:20px;z-index:1000;';
  var resetBtn = document.createElement('button');
  resetBtn.innerHTML = '&#x21BA; Reset View';
  resetBtn.style.cssText = [
    'display:none','padding:8px 16px','background:#141B2D','color:#00F5FF',
    'border:1px solid #00F5FF','border-radius:4px','cursor:pointer',
    'font-family:monospace','font-size:13px','transition:background 0.2s'
  ].join(';');
  resetBtn.onmouseenter = function(){ resetBtn.style.background='#1E293B'; };
  resetBtn.onmouseleave = function(){ resetBtn.style.background='#141B2D'; };
  btnWrap.appendChild(resetBtn);
  plotDiv.appendChild(btnWrap);

  /* ── Easing ── */
  function ease(t){ return t<0.5 ? 4*t*t*t : 1-Math.pow(-2*t+2,3)/2; }

  /* ── Animate globe rotation + zoom ── */
  function animateTo(toLon, toLat, toScale, cb) {
    if (isAnimating) return;
    isAnimating = true;
    var geo = plotDiv.layout.geo;
    var fromLon = geo.projection.rotation.lon;
    var fromLat = geo.projection.rotation.lat;
    var fromScale = geo.projection.scale || defaultScale;
    var dLon = toLon - fromLon;
    if (dLon > 180) dLon -= 360;
    if (dLon < -180) dLon += 360;
    var N = 60, f = 0;
    (function step() {
      f++;
      var t = ease(f/N);
      Plotly.relayout(plotDiv, {
        'geo.projection.rotation.lon': fromLon + dLon*t,
        'geo.projection.rotation.lat': fromLat + (toLat-fromLat)*t,
        'geo.projection.scale': fromScale + (toScale-fromScale)*t
      });
      if (f < N) requestAnimationFrame(step);
      else { isAnimating = false; if (cb) cb(); }
    })();
  }

  /* ── Click → zoom to city ── */
  plotDiv.on('plotly_click', function(ev) {
    if (isAnimating) return;
    var pt = ev.points[0];
    if (pt.curveNumber !== cityTraceIdx) return;
    animateTo(pt.lon, pt.lat, zoomScale, function() {
      Plotly.restyle(plotDiv, {
        'text': [detailLabels], 'marker.size': 12, 'textfont.size': 11
      }, [cityTraceIdx]);
      isZoomed = true;
      resetBtn.style.display = 'block';
    });
  });

  /* ── Reset button → zoom out ── */
  resetBtn.addEventListener('click', function() {
    if (isAnimating) return;
    Plotly.restyle(plotDiv, {
      'text': [simpleLabels], 'marker.size': 8, 'textfont.size': 9
    }, [cityTraceIdx]);
    animateTo(defaultLon, defaultLat, defaultScale, function() {
      isZoomed = false;
      resetBtn.style.display = 'none';
    });
  });
})();
"""

if _city_labels_data:
    _post_script_js = (_post_script_template
        .replace('__CITY_TRACE_IDX__', str(_city_trace_idx))
        .replace('__SIMPLE_LABELS__', json.dumps(_gc_labels_simple))
        .replace('__DETAIL_LABELS__', json.dumps(_gc_labels_detail))
        .replace('__DEFAULT_LON__', str(-150))
        .replace('__DEFAULT_LAT__', str(15))
    )
    _post_scripts = [_post_script_js]
else:
    _post_scripts = []

globe_path = OUTPUT_DIR / "world_lcoe_globe.html"
fig_globe.write_html(
    str(globe_path),
    include_plotlyjs=True,
    full_html=True,
    config={
        "scrollZoom": True,
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    },
    post_script=_post_scripts,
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

# Temporarily simplify title for GIF; keep colorbar visible as LCOE legend
fig_globe.update_layout(
    title=dict(
        text="<b>Global Hydrothermal Vent LCOE</b>",
        font=dict(color="#E2E8F0", size=14, family="monospace"),
        x=0.5, y=0.97,
    ),
    showlegend=False,
)

_frames = []
for _fi in range(_GIF_FRAMES):
    _lon = _START_LON + (_fi / _GIF_FRAMES) * 360
    fig_globe.update_layout(
        geo_projection_rotation_lon=_lon,
        width=_GIF_WIDTH, height=_GIF_HEIGHT,
        margin=dict(l=0, r=60, t=45, b=0),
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
