"""The VITISENSE decision interface, reading from the AGRARIAN data storage.

The preprocessing half of this container prepares what goes up to the
satellite. This half shows what came back: for each vineyard the current
recommendation, the days behind it, and the log of the real satellite passes.

It is deliberately part of the same application. The portal deploys one image
per node, the node already holds the preprocessing container, and the grower's
view draws on the same data, so a second image would mean a second deployment
to keep in step for no gain.

Connection settings come from the environment. The non-secret ones have
defaults, because they are the same for the whole project and a missing
variable should not leave the page blank; the credential has none and is read
by libpq itself from PGPASSWORD, so it never appears in this file.

Our own ground scripts hold that credential under AGRARIAN_DB_PASSWORD, while
libpq only ever looks at PGPASSWORD. Whichever of the two the platform injects,
the one is copied into the other below, so a deployment does not come up with a
page that reports the storage unreachable when the credential was in fact
supplied under the other name.
"""
import json
import os
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import psycopg2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

HERE = Path(__file__).resolve().parent

# The host changed on 14 September 2026; the AGRARIAN database guide still
# carries the old .177 address.
DB = {"host": os.getenv("AGRARIAN_DB_HOST", "10.160.101.65"),
      "port": os.getenv("AGRARIAN_DB_PORT", "5432"),
      "dbname": os.getenv("AGRARIAN_DB_NAME", "vitisense_db"),
      "user": os.getenv("AGRARIAN_DB_USER", "vitisense")}

# libpq reads only PGPASSWORD; the project's own variable is the other name.
CREDENTIAL = ("PGPASSWORD", "AGRARIAN_DB_PASSWORD")
for _name in CREDENTIAL:
    _value = os.getenv(_name)
    if _value:
        for _other in CREDENTIAL:
            os.environ.setdefault(_other, _value)
        break

router = APIRouter()

# The training pipeline stores the wet class as "excess_water" while the
# decision table, the rule layer and every document call it "excess". The
# database keeps the training spelling, so it is folded here, once, rather
# than leaving the page to disagree with the rest of the project.
WATER = "case when water_status = 'excess_water' then 'excess' else water_status end"
OBSERVED = ("case when water_status_observed = 'excess_water' then 'excess' "
            "else water_status_observed end")


def fold(value):
    """The wet class under its two spellings, compared as one.

    The SQL above folds the stored side; a message from the satellite carries
    whichever spelling the on-board image was built with, so the Python side is
    folded too and the two can be compared literally.
    """
    return "excess" if value == "excess_water" else value


def rows(sql: str, args: tuple = ()) -> list[dict]:
    """Run one query and return dictionaries, so the JSON needs no mapping.

    A short timeout on purpose: the storage is reachable only through the
    WireGuard tunnel, and a page that hangs is worse than a page that says
    plainly that the tunnel is down.
    """
    try:
        with psycopg2.connect(connect_timeout=5, **DB) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, args)
                names = [c.name for c in cur.description]
                return [dict(zip(names, r)) for r in cur.fetchall()]
    except psycopg2.Error as exc:
        # psycopg2 puts the whole connection string in some messages; only the
        # first line is shown, which carries the reason and not the settings.
        reason = str(exc).strip().splitlines()[0]
        raise HTTPException(status_code=503,
                            detail=f"the AGRARIAN data storage is not answering: {reason}")


def plain(value):
    """Dates and decimals, as JSON can carry them.

    round() in PostgreSQL returns numeric, which arrives as a Decimal and
    would otherwise be serialised as a string.
    """
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def clean(records: list[dict]) -> list[dict]:
    return [{k: plain(v) for k, v in r.items()} for r in records]


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard() -> str:
    """The grower's page. One file, no external resources: the node is not
    assumed to have internet access beyond the satellite link."""
    return (HERE / "dashboard.html").read_text(encoding="utf-8")


@router.get("/api/storage")
async def api_storage() -> dict:
    """What this container is trying to reach, and whether it gets there.

    The first question on a new node is never "what do the models say", it is
    "can this thing see the data storage at all". This answers it in one call,
    from inside the container, without opening a shell to Python. It reports
    the settings in force -- which come from the environment and may differ
    from the defaults compiled in -- but never the credential: only whether
    one was supplied.
    """
    reply = {"settings": dict(DB),
             "credential_supplied": any(os.getenv(n) for n in CREDENTIAL),
             "reachable": False}
    started = time.monotonic()
    try:
        with psycopg2.connect(connect_timeout=5, **DB) as conn:
            with conn.cursor() as cur:
                cur.execute("select current_database(), count(*) from predictions")
                database, days = cur.fetchone()
        reply.update(reachable=True, database=database, predictions=days,
                     round_trip_ms=round((time.monotonic() - started) * 1000))
    except psycopg2.Error as exc:
        reply["error"] = str(exc).strip().splitlines()[0]
    return reply


@router.get("/vitisense.png", include_in_schema=False)
async def logo() -> FileResponse:
    return FileResponse(HERE / "vitisense.png", media_type="image/png")


@router.get("/api/sites")
async def api_sites() -> list[dict]:
    """The two vineyards, with the PostGIS point unpacked for the map.

    Cantanhede's geometry was left null when the schema was loaded rather than
    invented; a site without a point is returned with lat and lon null and the
    page simply does not place a marker for it.
    """
    return clean(rows("""select pilot_id, name, region, soil_type, variety,
                                irrigated,
                                st_y(location) as lat, st_x(location) as lon
                         from sites order by pilot_id"""))


@router.get("/api/range")
async def api_range() -> dict:
    """The span the series covers, so the date picker cannot leave it."""
    got = rows("""select min(day) as first_day, max(day) as last_day,
                         count(*) as days
                  from predictions""")
    return {k: plain(v) for k, v in got[0].items()}


@router.get("/api/day")
async def api_day(day: str) -> list[dict]:
    """Both vineyards on one chosen day — the decision as it stood that day."""
    return clean(rows(f"""select p.pilot_id, s.name, p.day, p.soil_humidity_pct,
                                 {WATER} as water_status, p.growth_stage,
                                 p.recommendation, p.humidity_observed,
                                 p.in_test_set
                          from predictions p join sites s using (pilot_id)
                          where p.day = %s order by p.pilot_id""", (day,)))


@router.get("/api/latest")
async def api_latest() -> list[dict]:
    """The current recommendation for each vineyard — what the page opens on.

    The newest row is not always a complete decision: at the end of the series
    some days carry a growth stage and no soil reading, and a card showing
    three dashes would say nothing. The newest day that actually produced a
    recommendation is the one a grower acts on.
    """
    return clean(rows(f"""select distinct on (pilot_id)
                                 p.pilot_id, s.name, p.day, p.soil_humidity_pct,
                                 {WATER} as water_status, p.growth_stage,
                                 p.recommendation
                          from predictions p join sites s using (pilot_id)
                          where p.recommendation is not null
                          order by p.pilot_id, p.day desc"""))


@router.get("/api/predictions")
async def api_predictions(pilot: int | None = None,
                          days: int = Query(30, ge=1, le=400)) -> list[dict]:
    """The most recent decisions, newest first, optionally for one vineyard.

    Counted per vineyard, not over the two together. The two series do not end
    on the same day, so a plain limit on the joined rows fills the whole table
    with whichever vineyard runs latest, and the selector reads "both" above a
    page showing one.

    Days with no recommendation are left out. At the end of the series the vine
    stage runs a few days past the soil reading, and a row of dashes is not a
    decision; the note under the table says so rather than the table implying
    the model fell silent.
    """
    where = "where recommendation is not null"
    if pilot:
        where += " and pilot_id = %s"
    args = (pilot, days) if pilot else (days,)
    return clean(rows(f"""select pilot_id, day, soil_humidity_pct, water_status,
                                 growth_stage, recommendation, humidity_observed,
                                 water_status_observed, growth_stage_observed,
                                 in_test_set
                          from (select pilot_id, day, soil_humidity_pct,
                                       {WATER} as water_status,
                                       growth_stage, recommendation,
                                       humidity_observed,
                                       {OBSERVED} as water_status_observed,
                                       growth_stage_observed, in_test_set,
                                       row_number() over (partition by pilot_id
                                                          order by day desc) as seq
                                  from predictions {where}) ranked
                          where seq <= %s
                          order by day desc, pilot_id""", args))


@router.get("/api/orbit")
async def api_orbit() -> list[dict]:
    """What came down from the satellite, beside what the ground computed.

    Every other table on this page reports a figure computed on the ground.
    This one is the end-to-end check: each message the spacecraft sent is read
    back from the broker log as it arrived, and the stored prediction for the
    same vineyard and day is set next to it.

    `agrees` is null rather than false wherever there is nothing to compare.
    The campaign deliberately flew days from outside the stored window, and a
    message carrying no recommendation is the soil half on its own, which the
    on-board container published separately until image 1.2. Calling either of
    those a disagreement would be a false alarm, and it is the alarm that
    matters here.
    """
    stored = {(r["pilot_id"], str(r["day"])): r
              for r in rows(f"""select pilot_id, day, soil_humidity_pct,
                                       {WATER} as water_status,
                                       growth_stage, recommendation
                                from predictions""")}

    out = []
    for message in rows("""select received_at, payload from fds_messages
                           order by received_at desc"""):
        try:
            onboard = json.loads(message["payload"])
        except (TypeError, ValueError):
            continue
        day = None
        if onboard.get("timestamp") is not None:
            day = datetime.fromtimestamp(onboard["timestamp"],
                                         tz=timezone.utc).date().isoformat()
        ground = stored.get((onboard.get("pilot_id"), day))
        if not ground or not onboard.get("recommendation"):
            agrees = None
        else:
            agrees = all(fold(ground[field]) == fold(onboard.get(field))
                         for field in ("water_status", "growth_stage",
                                       "recommendation"))
        out.append({"received_at": plain(message["received_at"]),
                    "pilot_id": onboard.get("pilot_id"),
                    "day": day,
                    "onboard": clean([onboard])[0],
                    "ground": {k: plain(v) for k, v in ground.items()} if ground else None,
                    "agrees": agrees})
    return out


@router.get("/api/transmissions")
async def api_transmissions() -> list[dict]:
    """Every real satellite pass, newest first."""
    return clean(rows("""select sent_at, pilot_id, day, model, wire_bytes,
                                encoding, returned_intact, note
                         from transmissions order by sent_at desc"""))


@router.get("/api/kpi")
async def api_kpi() -> list[dict]:
    """Agreement with the field, per vineyard — the figures the KPIs report.

    Each column is averaged over the days where that observation exists, not
    over the days where all three do, so one missing field does not silently
    shrink the other two.
    """
    return clean(rows("""
        select pilot_id,
               count(*) as days,
               round((avg(abs(soil_humidity_pct - humidity_observed))
                      filter (where humidity_observed is not null))::numeric, 2)
                   as humidity_error_pct,
               round((100 * avg((water_status = water_status_observed)::int)
                      filter (where water_status_observed is not null))::numeric, 1)
                   as water_status_agreement_pct,
               round((100 * avg((growth_stage = growth_stage_observed)::int)
                      filter (where growth_stage_observed is not null))::numeric, 1)
                   as growth_stage_agreement_pct
        from predictions group by pilot_id order by pilot_id"""))


@router.get("/api/rules")
async def api_rules() -> list[dict]:
    """How often each recommendation has actually been produced."""
    return clean(rows("""select recommendation, count(*) as days,
                                min(day) as first_day, max(day) as last_day
                         from predictions where recommendation is not null
                         group by recommendation order by days desc"""))
