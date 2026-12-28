"""Grounded weather prose and matched numeric representations of the same facts."""

import numpy as np
import pandas as pd

NUMERICAL_FIELDS = (
    "onshore_wind",
    "offshore_wind",
    "southern_irradiance",
    "previous_onshore_wind",
    "previous_offshore_wind",
    "previous_southern_irradiance",
)


def describe_site(site):
    """Produce a detailed evidence caption for a delivery and archived weather site."""
    location = site.location.replace("_", " ")
    if pd.isna(site.new_available_at):
        return f"No eligible archived forecast for {location} at {site.valid_hour:%H:%M UTC}."
    summary = (
        f"At {location}, the forecast for {site.valid_hour:%H:%M UTC} is "
        f"{site.new_wind_speed_100m:.1f} m/s at 100 m from {site.new_wind_direction_100m:.0f}°, "
        f"{site.new_shortwave_radiation:.0f} W/m² irradiance, "
        f"{site.new_cloud_cover:.0f}% cloud and {site.new_temperature_2m:.1f} °C."
    )
    if pd.notna(site.yesterday_available_at):
        summary += (
            f" Yesterday’s comparable forecast was {site.yesterday_wind_speed_100m:.1f} m/s "
            f"and {site.yesterday_shortwave_radiation:.0f} W/m²."
        )
    if pd.notna(site.old_available_at):
        summary += (
            " Relative to the preceding archived run for this hour, "
            f"wind is {site.change_old_wind_speed_100m:+.1f} m/s and irradiance is "
            f"{site.change_old_shortwave_radiation:+.0f} W/m²."
        )
    if pd.notna(site.auction_available_at):
        summary += (
            " Against the auction-anchor cutoff, wind is "
            f"{site.change_auction_wind_speed_100m:+.1f} m/s and irradiance is "
            f"{site.change_auction_shortwave_radiation:+.0f} W/m²."
        )
    if site.wind_revision_expected_hours:
        summary += (
            " The large wind revision persists for "
            f"{site.wind_revision_expected_hours} checked forecast hour(s)."
        )
    if site.solar_revision_expected_hours:
        summary += (
            " The large solar revision persists for "
            f"{site.solar_revision_expected_hours} checked forecast hour(s)."
        )
    if site.front_like_signal:
        summary += " The wind, cloud and temperature revisions form a front-like signal."
    return summary


def weather_fact_vector(sites):
    sites = sites.set_index("location")
    now, old = [], []
    for location, variable, precision in [
        ("north_onshore", "wind_speed_100m", 1),
        ("north_sea", "wind_speed_100m", 1),
        ("south", "shortwave_radiation", 0),
    ]:

        def rounded(field, where=location, kind=variable, digits=precision):
            return round(float(sites.at[where, f"{field}_{kind}"]), digits)

        now.append(rounded("new"))
        old.append(rounded("old"))
    return tuple(now + old)


def weather_language(values):
    on, sea, solar, old_on, old_sea, old_solar = values
    factual = (
        f"For the specified delivery, forecast 100 m wind is {on:.1f} m/s at the northern "
        f"onshore site and {sea:.1f} m/s at the North Sea site. Forecast surface solar "
        f"irradiance is {solar:.0f} W/m² at the southern site."
    )
    if np.isfinite(values[3:]).all():
        revised = (
            factual + f" The preceding eligible archived run forecast {old_on:.1f} and "
            f"{old_sea:.1f} m/s at those wind sites and {old_solar:.0f} W/m² at the southern "
            "site, for the same delivery hour."
        )
        wind_delta = ((on - old_on) + (sea - old_sea)) / 2
        solar_delta = (solar - old_solar) / 50
        signal = wind_delta + solar_delta
        direction = "downward" if signal >= 1 else "upward" if signal <= -1 else "unspecified"
        physical = (
            "The stronger renewable resource could reduce demand for conventional output."
            if direction == "downward"
            else "The weaker renewable resource could increase demand for conventional output."
            if direction == "upward"
            else "The renewable signals are small or offsetting."
        )
    else:
        revised = factual + " A preceding verified forecast for this delivery is unavailable."
        physical = "The change in renewable availability cannot be established from one forecast."
        direction = "unspecified"
    informed = (
        revised + " " + physical + " The effect depends on expectations already priced at auction."
    )
    directional = informed + (
        f" Conditional hypothesis for this delivery: {direction} pressure on the German "
        "intraday settlement-price spread relative to day-ahead, with uncertain magnitude."
        if direction != "unspecified"
        else " There is no directional spread hypothesis for this delivery."
    )
    return {"T04": factual, "T05": revised, "T06": informed, "T07": directional}, direction


def briefing(origin, sites, analogues, operational, background):
    values = weather_fact_vector(sites)
    variants, direction = weather_language(values)
    north = sites.set_index("location").loc["north_onshore"]
    yesterday = north.yesterday_wind_speed_100m
    recap = (
        f"The corresponding yesterday forecast at the north onshore site was {yesterday:.1f} m/s."
        if np.isfinite(yesterday)
        else "The comparable yesterday forecast is unavailable."
    )
    today = f"Known day-ahead price for the delivery is {origin.auction:.2f} EUR/MWh."
    age = north.forecast_age_hours
    uncertainty = (
        f"The latest eligible run has been available for {age:.1f} hours. "
        "Resource conditions are forecast weather proxies; demand and unavailable capacity "
        "are not inferred from them."
    )
    anchor_delta = north.change_auction_wind_speed_100m
    anchor = (
        f"North onshore wind changed by {anchor_delta:+.1f} m/s after the verified "
        "auction-anchor availability cutoff."
        if np.isfinite(anchor_delta)
        else "The auction-cutoff weather vintage is unavailable."
    )
    if bool(north.rapid_wind_revision) or bool(north.rapid_solar_revision):
        surprise = "At least one north onshore weather revision exceeds its development threshold."
    else:
        surprise = "The north onshore revisions do not establish an exceptional weather update."
    if operational:
        news = " ".join(
            f"Operational notice for {row.asset or row.zone} overlaps delivery."
            for _, row in operational
        )
    else:
        news = "No verified operational notice in the available archive overlaps this delivery."
    context = " ".join((today, recap, variants["T05"], anchor, surprise, uncertainty, news))
    if analogues:
        context += " " + analogues["text"]
    return {
        "episode_id": origin.episode_id,
        "issue": origin.issue,
        "delivery": origin.delivery,
        "briefing": context,
        "narrative_factual": variants["T04"],
        "narrative_revision": variants["T05"],
        "narrative_informed": variants["T06"],
        "narrative_directional": variants["T07"],
        "direction": direction,
        "numerical_vector": list(values),
        "weather_source": "Open-Meteo ECMWF IFS Single Runs archive",
        "weather_run_release": pd.Timestamp(sites.new_available_at.max()),
        "operational_source_ids": [row.document_id for _, row in operational],
        "background_source_ids": [row.document_id for row in background],
        "analogue_ids": analogues["ids"] if analogues else [],
        "analogue_text": analogues["text"] if analogues else "",
    }
