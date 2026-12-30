def pm25_to_aqi(pm25: float) -> tuple[int, str, str, str]:
    if pm25 is None or pm25 < 0:
        pm25 = 0.0

    c = int(pm25 * 10) / 10.0

    breakpoints = [
        (0.0, 9.0, 0, 50, "Good", "#00E400",
         "Air quality is satisfactory. Ideal for outdoor activities."),
        (9.1, 35.4, 51, 100, "Moderate", "#FFFF00",
         "Acceptable quality. Unusually sensitive individuals should consider limiting prolonged outdoor exertion."),
        (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups", "#FF7E00",
         "Children, elderly, and people with asthma or heart disease should reduce prolonged outdoor exertion."),
        (55.5, 125.4, 151, 200, "Unhealthy", "#FF0000",
         "Everyone may experience health effects; sensitive groups should avoid prolonged outdoor exertion."),
        (125.5, 225.4, 201, 300, "Very Unhealthy", "#8F3F97",
         "Health alert: Everyone should avoid prolonged outdoor exertion and keep windows closed."),
        (225.5, 500.4, 301, 500, "Hazardous", "#7E0023",
         "Emergency conditions! Stay indoors with air purification if possible and wear an N95 mask outside."),
    ]

    for c_low, c_high, i_low, i_high, category, color, advisory in breakpoints:
        if c_low <= c <= c_high:
            aqi = round(((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low)
            return aqi, category, color, advisory

    return 500, "Hazardous", "#7E0023", "Emergency conditions! Stay indoors and avoid all outdoor exertion."


def get_personalized_advisory(aqi: int, profile: str) -> dict[str, str]:
    if aqi <= 50:
        base = {
            "General Public": ("No mask needed", "Anytime", "Keep windows open for fresh ventilation"),
            "Asthma / Respiratory": ("No mask needed", "Safe all day", "Natural ventilation is fine"),
            "Children & Elderly": ("No mask needed", "Safe for outdoor play & walks", "Keep windows open"),
            "Outdoor Athlete": ("No mask needed", "Ideal for high-intensity training", "Open ventilation recommended"),
        }
    elif aqi <= 100:
        base = {
            "General Public": ("No mask needed", "Normal outdoor schedule", "Open windows during breezy hours"),
            "Asthma / Respiratory": ("Optional surgical/KF94 if sensitive", "Prefer morning/post-rain", "Close windows near busy roads"),
            "Children & Elderly": ("No mask needed", "Light-to-moderate activity ok", "Monitor for mild coughing"),
            "Outdoor Athlete": ("No mask needed", "Reduce very long endurance sessions slightly", "Ventilate indoors mid-day"),
        }
    elif aqi <= 150:
        base = {
            "General Public": ("Mask recommended on dusty roads", "Limit prolonged heavy exertion", "Partially close windows at peak traffic"),
            "Asthma / Respiratory": ("Wear KN95/N95 outdoors", "Move workouts indoors", "Keep windows closed; keep inhaler nearby"),
            "Children & Elderly": ("Wear well-fitted mask outdoors", "Short outdoor walks only", "Keep windows shut during peak hours"),
            "Outdoor Athlete": ("Avoid intense outdoor cardio", "Shift interval training indoors", "Keep indoor gym filtered"),
        }
    elif aqi <= 200:
        base = {
            "General Public": ("Wear KN95/N95 mask outdoors", "Avoid prolonged outdoor exercise", "Keep windows closed"),
            "Asthma / Respiratory": ("N95 required for any outdoor trip", "Avoid outdoor exertion completely", "Seal windows & run air purifier if available"),
            "Children & Elderly": ("Wear KN95/N95 if stepping out", "Stay indoors as much as possible", "Keep windows closed"),
            "Outdoor Athlete": ("Cancel outdoor training", "Indoor workouts only", "Close windows and hydrate well"),
        }
    else:
        base = {
            "General Public": ("N95/N99 mask strictly required", "Stay indoors; avoid outdoor activity", "Keep all windows and doors tightly shut"),
            "Asthma / Respiratory": ("Avoid going outside", "Strict indoor rest; keep rescue meds ready", "Use air purifier continuously if available"),
            "Children & Elderly": ("Avoid going outside", "Remain indoors all day", "Keep indoor air tightly sealed from outside dust"),
            "Outdoor Athlete": ("Zero outdoor training", "Light indoor mobility/recovery only", "Avoid opening windows until AQI drops"),
        }

    mask, workout, ventilation = base.get(profile, base["General Public"])
    return {"mask": mask, "workout": workout, "ventilation": ventilation}