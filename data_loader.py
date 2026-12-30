import os
import time
import requests
import pandas as pd

# 4 cities in Bangladesh with distinct microclimates
CITIES = {
    "Chattogram": {"lat": 22.3569, "lon": 91.7832},
    "Dhaka": {"lat": 23.8103, "lon": 90.4125},
    "Rajshahi": {"lat": 24.3745, "lon": 88.6042},
    "Sylhet": {"lat": 24.8949, "lon": 91.8687},
}

START_DATE = "2022-08-05"
END_DATE = "2026-11-20"
TIMEZONE = "Asia/Dhaka"

AQ_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
    "dust",
    "us_aqi",
]

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
]


def fetch_json(url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            print(f"  Attempt {attempt + 1} failed: {e}")
            time.sleep(2)
    raise RuntimeError(f"Failed to fetch data from {url}")


def fetch_city_data(city: str, lat: float, lon: float) -> pd.DataFrame:
    print(f"Fetching data for {city}...")

    aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aq_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(AQ_VARS),
        "timezone": TIMEZONE,
    }
    aq_data = fetch_json(aq_url, aq_params)
    aq_df = pd.DataFrame(aq_data["hourly"])

    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": TIMEZONE,
    }
    weather_data = fetch_json(weather_url, weather_params)
    weather_df = pd.DataFrame(weather_data["hourly"])

    merged = pd.merge(aq_df, weather_df, on="time", how="inner")
    merged.insert(0, "city", city)
    merged["time"] = pd.to_datetime(merged["time"])
    print(f"  -> {city}: {len(merged):,} hourly rows fetched.")
    return merged


def main():
    output_dir = os.path.join("data", "raw")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "bd_air_weather_2022_2026.csv")

    all_dfs = []
    for city, coords in CITIES.items():
        city_df = fetch_city_data(city, coords["lat"], coords["lon"])
        all_dfs.append(city_df)
        time.sleep(1)

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_csv(output_path, index=False)

    print(f"\nSaved combined dataset to: {output_path}")
    print(f"Total rows: {len(final_df):,} | Total columns: {len(final_df.columns)}")


if __name__ == "__main__":
    main()