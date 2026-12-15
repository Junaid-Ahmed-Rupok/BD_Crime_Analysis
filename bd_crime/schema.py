"""Column names, class labels and fixed category lists for the dataset."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "bd_crime_sample.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TARGET = "crime"
SEED = 42

# Class labels, in the order of their integer codes (0..5).
CLASSES = ["murder", "rape", "assault", "bodyfound", "kidnap", "robbery"]

# Places (police station areas) that appear in the sample data. The model
# uses each place's position in this sorted list as its code.
PLACES = [
    "aftabnagar", "ashulia", "badda", "bangshal", "buet", "cantonment",
    "chawkbazar", "demra", "dhaka university", "dhamrai", "dhanmondi",
    "gabtoli", "gulshan", "hazaribagh", "mohammadpur", "rampura", "savar",
    "uttarkhan",
]

# Columns that are constant in the sample data ("dhaka") and carry no signal.
DROPPED = ["incident_district", "incident_division"]

# Model inputs, in the order the model expects them.
FEATURES = [
    "incident_month", "incident_week", "incident_weekday", "weekend",
    "part_of_the_day", "latitude", "longitude", "incident_place",
    "max_temp", "avg_temp", "min_temp", "weather_code", "precip",
    "humidity", "visibility", "cloudcover", "heatindex", "season",
    "household", "male_population", "female_population", "total_population",
    "gender_ration", "average_household_size", "density_per_kmsq",
    "literacy_rate", "religious_institution", "playground", "park",
    "police_station", "cyber_cafe", "school", "college", "cinema",
]

CATEGORICAL = {"incident_place": PLACES}

# Short descriptions, used by the web app, the CLI and the docs.
FEATURE_DESCRIPTIONS = {
    "incident_month": "Month of the incident (1-12)",
    "incident_week": "Week of the year (1-53)",
    "incident_weekday": "Day of the week code (0-6; 5 and 6 are the weekend days)",
    "weekend": "1 if the incident was on a weekend, else 0",
    "part_of_the_day": "Part of the day code (0-4)",
    "latitude": "Latitude of the incident",
    "longitude": "Longitude of the incident",
    "incident_place": "Place name, one of: " + ", ".join(PLACES),
    "max_temp": "Maximum temperature that day (C)",
    "avg_temp": "Average temperature that day (C)",
    "min_temp": "Minimum temperature that day (C)",
    "weather_code": "Weather condition code (e.g. 113 clear, 176 patchy rain, 353 light shower)",
    "precip": "Precipitation (mm)",
    "humidity": "Relative humidity (%)",
    "visibility": "Visibility (km)",
    "cloudcover": "Cloud cover (%)",
    "heatindex": "Heat index (C)",
    "season": "Season code in the data: 1 = Mar-May, 2 = Jun-Nov, 3 = Dec-Feb",
    "household": "Number of households in the area",
    "male_population": "Male population of the area",
    "female_population": "Female population of the area",
    "total_population": "Total population of the area",
    "gender_ration": "Males per 100 females in the area",
    "average_household_size": "Average household size in the area",
    "density_per_kmsq": "Population per square kilometre",
    "literacy_rate": "Literacy rate of the area (%)",
    "religious_institution": "Number of religious institutions",
    "playground": "Number of playgrounds",
    "park": "Number of parks",
    "police_station": "Number of police stations",
    "cyber_cafe": "Number of cyber cafes",
    "school": "Number of schools",
    "college": "Number of colleges",
    "cinema": "Number of cinemas",
}
