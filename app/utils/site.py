"""Per-deployment settings, read from env vars (.env) so one codebase can serve more than one survey.

Defaults are the Gulf of America (BOEM) deployment. A second deployment (e.g. the NOAA 2025 Arctic
bowhead survey) is a separate checkout with its own .env, data directory, port and login.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

COMET_WORKSPACE = os.getenv("COMET_WORKSPACE")
COMET_PROJECT = os.getenv("COMET_PROJECT", "boem")

# Flight allowlist, one flight basename per line. FLIGHT_ALLOWLIST="" disables the filter, for a Comet
# project that holds only this survey's flights.
_allowlist = os.getenv("FLIGHT_ALLOWLIST", str(DATA_DIR / "gulf_flights.txt"))
FLIGHT_ALLOWLIST = Path(_allowlist) if _allowlist else None

PAGE_TITLE = os.getenv("SITE_PAGE_TITLE", "Bureau of Ocean Energy Management - Gulf of America Biodiversity Survey")
SITE_SHORT_NAME = os.getenv("SITE_SHORT_NAME", "BOEM Biodiversity Survey")
SITE_TITLE = os.getenv("SITE_TITLE", "Bureau of Ocean Energy Management Biodiversity Survey")
SITE_TAGLINE = os.getenv(
    "SITE_TAGLINE",
    "Visualize biodiversity from aerial surveys of offshore energy areas—AI-assisted detection and "
    "classification of marine wildlife to support environmental assessment.",
)
SITE_ABOUT = os.getenv(
    "SITE_ABOUT",
    "Use this tool to explore biodiversity data from airborne surveys. The pipeline using AI vision models to "
    "detect and classify marine species in aerial imagery. The outputs of these models inform offshore project "
    "development with rapid, cost-effective biological monitoring. The viewer provides interactive maps, species "
    "analysis, and image galleries of detections. The tool was developed by the University of Florida in "
    "collaboration with the Bureau of Ocean Energy Management, US Fish and Wildlife Service, and USGS",
)

# Score gate for a project with no production-tagged detection run carrying production_score_gate
# (models trained elsewhere, not yet evaluated on this survey). Unset: that case is an error.
_gate = os.getenv("SCORE_GATE")
SCORE_GATE = float(_gate) if _gate else None


def comet_url(experiment: str = "") -> str:
    return f"https://www.comet.com/{COMET_WORKSPACE}/{COMET_PROJECT}/{experiment}"
