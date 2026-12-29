import csv
import datetime as dt
import email.utils
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Fokus Wilayah Tangerang Raya (3 Daerah Administratif di Provinsi Banten)
TANGERANG_RAYA = [
    {
        "region": "Kota Tangerang",
        "area_note": "Pusat Kota / Kawasan Industri & Bandara",
        "latitude": -6.1783,
        "longitude": 106.6319,
    },
    {
        "region": "Kota Tangerang Selatan",
        "area_note": "Serpong / Ciputat / Kawasan Permukiman & Komersial",
        "latitude": -6.2886,
        "longitude": 106.7179,
    },
    {
        "region": "Kabupaten Tangerang",
        "area_note": "Tigaraksa / Balaraja / Kawasan Manufaktur Barat",
        "latitude": -6.2636,
        "longitude": 106.4844,
    },
]

# Parameter Kualitas Udara (Open-Meteo Air Quality API)
AQ_HOURLY_PARAMS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "aerosol_optical_depth",
    "dust",
    "uv_index",
    "uv_index_clear_sky",
    "us_aqi",
    "european_aqi",
]

# Parameter Meteorologi Pendukung (Open-Meteo Historical Weather API)
WEATHER_HOURLY_PARAMS = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "surface_pressure",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
]


def fetch_json(base_url: str, params: dict) -> tuple[dict, str]:
    query = urllib.parse.urlencode(params)
    url = f"{base_url}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "BigDataTangerangRaya/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            server_date = resp.headers.get("Date", "")
            data = json.loads(resp.read().decode("utf-8"))
            return data, server_date
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {base_url}: {err_body}") from e


def resolve_date_range() -> tuple[str, str]:
    """Tentukan rentang tanggal tahun 2026 berdasarkan tanggal arsip terbaru server Open-Meteo."""
    probe_params = {
        "latitude": -6.1783,
        "longitude": 106.6319,
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "hourly": "temperature_2m",
        "timezone": "Asia/Jakarta",
    }
    _, server_date_hdr = fetch_json("https://archive-api.open-meteo.com/v1/archive", probe_params)
    if server_date_hdr:
        srv_dt = email.utils.parsedate_to_datetime(server_date_hdr).date()
    else:
        srv_dt = dt.date.today()

    # Archive ERA5 biasanya memiliki jeda 5 hari dari hari ini
    end_dt = srv_dt - dt.timedelta(days=5)
    if end_dt.year >= 2026:
        start_dt = dt.date(2026, 1, 1)
        # Jika masih awal tahun 2026 (< 140 hari), mundurkan start_date agar total 3 kota tetap > 10.000 baris
        if (end_dt - start_dt).days < 150:
            start_dt = end_dt - dt.timedelta(days=365)
    else:
        # Fallback jika jam server berada sebelum 2026: ambil 1 tahun penuh terakhir
        start_dt = dt.date(end_dt.year, 1, 1)
        if (end_dt - start_dt).days < 150:
            start_dt = end_dt - dt.timedelta(days=365)

    return start_dt.isoformat(), end_dt.isoformat()


def main():
    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "dataset_pm25_tangerang_raya.csv"
    summary_path = out_dir / "ringkasan_tangerang_raya.json"

    start_date, end_date = resolve_date_range()
    print(f"[INFO] Rentang waktu crawling: {start_date} s.d. {end_date}")

    all_rows = []
    combined_units = {}
    region_stats = {}

    for loc in TANGERANG_RAYA:
        region = loc["region"]
        lat = loc["latitude"]
        lon = loc["longitude"]
        print(f"[INFO] Crawling data Air Quality & Cuaca untuk {region} ({lat}, {lon})...")

        aq_data, _ = fetch_json(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": ",".join(AQ_HOURLY_PARAMS),
                "timezone": "Asia/Jakarta",
            },
        )
        time.sleep(0.3)

        wx_data, _ = fetch_json(
            "https://archive-api.open-meteo.com/v1/archive",
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": ",".join(WEATHER_HOURLY_PARAMS),
                "timezone": "Asia/Jakarta",
            },
        )
        time.sleep(0.3)

        combined_units.update(aq_data.get("hourly_units", {}))
        combined_units.update(wx_data.get("hourly_units", {}))

        aq_hourly = aq_data["hourly"]
        wx_hourly = wx_data["hourly"]

        wx_by_time = {
            t: {p: wx_hourly[p][i] for p in WEATHER_HOURLY_PARAMS}
            for i, t in enumerate(wx_hourly["time"])
        }

        pm25_vals = []
        temp_vals = []
        aqi_vals = []
        region_row_count = 0

        for i, t in enumerate(aq_hourly["time"]):
            if t not in wx_by_time:
                continue
            wx_vals = wx_by_time[t]
            pm25_v = aq_hourly["pm2_5"][i]
            temp_v = wx_vals["temperature_2m"]
            aqi_v = aq_hourly["us_aqi"][i]

            # Hanya simpan baris yang memiliki data cuaca & PM2.5 valid
            if pm25_v is None or temp_v is None:
                continue

            row = {
                "region": region,
                "latitude": lat,
                "longitude": lon,
                "elevation": wx_data.get("elevation"),
                "time": t,
            }
            for p in AQ_HOURLY_PARAMS:
                row[p] = aq_hourly[p][i]
            for p in WEATHER_HOURLY_PARAMS:
                row[p] = wx_vals[p]

            all_rows.append(row)
            region_row_count += 1
            pm25_vals.append(pm25_v)
            temp_vals.append(temp_v)
            if aqi_v is not None:
                aqi_vals.append(aqi_v)

        region_stats[region] = {
            "rows": region_row_count,
            "elevation_m": wx_data.get("elevation"),
            "aq_grid": [aq_data.get("latitude"), aq_data.get("longitude")],
            "wx_grid": [wx_data.get("latitude"), wx_data.get("longitude")],
            "pm2_5_avg": round(sum(pm25_vals) / len(pm25_vals), 2) if pm25_vals else None,
            "pm2_5_min": min(pm25_vals) if pm25_vals else None,
            "pm2_5_max": max(pm25_vals) if pm25_vals else None,
            "temp_avg": round(sum(temp_vals) / len(temp_vals), 2) if temp_vals else None,
            "temp_min": min(temp_vals) if temp_vals else None,
            "temp_max": max(temp_vals) if temp_vals else None,
            "us_aqi_avg": round(sum(aqi_vals) / len(aqi_vals), 2) if aqi_vals else None,
            "us_aqi_max": max(aqi_vals) if aqi_vals else None,
        }

    fieldnames = (
        ["region", "latitude", "longitude", "elevation", "time"]
        + AQ_HOURLY_PARAMS
        + WEATHER_HOURLY_PARAMS
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    null_counts = {col: sum(1 for r in all_rows if r[col] is None) for col in fieldnames}

    summary = {
        "start_date": start_date,
        "end_date": end_date,
        "total_rows": len(all_rows),
        "total_columns": len(fieldnames),
        "columns": fieldnames,
        "units": combined_units,
        "region_stats": region_stats,
        "missing_values": null_counts,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[SUKSES] Total baris dataset Tangerang Raya: {len(all_rows):,} baris")
    print(f"[SUKSES] Total kolom: {len(fieldnames)} kolom")
    print(f"[SUKSES] File CSV disimpan di: {csv_path}")
    print("\nRingkasan Statistik per Wilayah Tangerang Raya:")
    for reg, st in region_stats.items():
        print(
            f"  - {reg}: {st['rows']:,} baris | Elevasi: {st['elevation_m']}m | "
            f"PM2.5 rata-rata: {st['pm2_5_avg']} (min {st['pm2_5_min']}, maks {st['pm2_5_max']}) ug/m3 | "
            f"Suhu rata-rata: {st['temp_avg']} C (min {st['temp_min']}, maks {st['temp_max']}) | "
            f"US AQI rata-rata: {st['us_aqi_avg']} (maks {st['us_aqi_max']})"
        )

    total_nulls = sum(null_counts.values())
    print(f"\nTotal Missing Values di seluruh kolom: {total_nulls}")
    if total_nulls > 0:
        for col, cnt in null_counts.items():
            if cnt > 0:
                print(f"  - {col}: {cnt}")


if __name__ == "__main__":
    main()
