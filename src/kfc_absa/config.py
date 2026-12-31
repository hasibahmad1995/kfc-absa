"""Project-wide paths."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = PROJECT_ROOT / ".env"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "raw_reviews.json"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "reviews.csv"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "kfc_absa.db"

# The restaurant the reviews come from: the place scripts/run_scrape.py downloads (its Google Maps data_id). The database keeps it in
# reviews.restaurant, so more restaurants can be added later without changing the code that reads it.
RESTAURANT = "KFC Itis"
RESTAURANT_DATA_ID = "0x46920fe83f431ac5:0x9645afeacf4bea1a"
