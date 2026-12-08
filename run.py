"""Pipeline entry point: pull → features → pre-join → journey → post-join → score → write."""

import pandas as pd
import redshift_connector
from dotenv import load_dotenv

load_dotenv()                     # must run before config reads REDSHIFT_PASSWORD

import config as cfg
import queries
import pipeline


# Redshift I/O
INSERT_COLS = (
    "(base_date, phone_number, display_name, channel, drop_off_stage, drop_off_time, "
    "status, priority_level, total_session, knock_off_reason)"
)
BATCH_SIZE = 500


def run_sql(sql: str) -> pd.DataFrame:
    with redshift_connector.connect(**cfg.REDSHIFT) as conn, conn.cursor() as cur:
        cur.execute(sql)
        df = cur.fetch_dataframe()
    return df if df is not None else pd.DataFrame()


def insert_rows(table: str, out_call: pd.DataFrame, out_nc: pd.DataFrame, base_ts) -> int:
    all_rows = pd.concat([out_call, out_nc], ignore_index=True)
    today_date = base_ts.strftime("%Y-%m-%d")
    values = [_row_value(r, today_date) for _, r in all_rows.iterrows()]

    inserted = 0
    with redshift_connector.connect(**cfg.REDSHIFT) as conn, conn.cursor() as cur:
        for i in range(0, len(values), BATCH_SIZE):
            chunk = values[i:i + BATCH_SIZE]
            cur.execute(f"INSERT INTO {table} {INSERT_COLS} VALUES\n" + ",\n".join(chunk))
            inserted += len(chunk)
        conn.commit()
    return inserted


def _row_value(r, today_date: str) -> str:
    dot = pd.to_datetime(r["drop_off_time"])
    return (
        f"(DATE '{today_date}', {_esc(r['phone_number'])}, {_esc(r['display_name'])}, "
        f"{_esc(r['channel'])}, {_esc(r['drop_off_stage'])}, "
        f"TIMESTAMP '{dot:%Y-%m-%d %H:%M:%S}', "
        f"{_esc(r['status'])}, {_esc(r['priority_level'])}, "
        f"{int(r['total_session'])}, {_esc(r['knock_off_reason'])})"
    )


def _esc(v) -> str:
    if pd.isna(v):
        return "NULL"
    return "'" + str(v).replace("'", "''") + "'"


# Pipeline steps
def pull_events() -> pd.DataFrame:
    events = run_sql(queries.events_sql(cfg.LOOKBACK_HOURS_MIN, cfg.LOOKBACK_HOURS_MAX))
    events = events[events["phone_number"].notna()].copy()
    events["event_timestamp"] = pd.to_datetime(events["event_timestamp"])
    return events.sort_values(["phone_number", "event_timestamp", "event"]).reset_index(drop=True)


def pull_history() -> pd.DataFrame:
    hist = run_sql(queries.lookback_sql(cfg.LOOKBACK_DAYS))
    hist["phone_number"] = hist["phone_number"].map(pipeline.norm_phone)
    return hist


def pull_journey(to_join: pd.DataFrame) -> pd.DataFrame:
    phones = to_join["phone_number"].dropna().drop_duplicates().tolist()
    if not phones:
        return pd.DataFrame(columns=["phone_number", "created_at", "channels",
                                     "full_name", "decision_state", "current_loan_status", "rn"])
    phone_list_sql = ",".join(f"'{p}'" for p in phones)
    cj = run_sql(queries.journey_sql(phone_list_sql, cfg.USE_JOURNEY_WINDOW, cfg.JOURNEY_LOOKBACK_HOURS))
    cj["created_at"] = pd.to_datetime(cj["created_at"])
    return cj


# Orchestration
def main():
    # 1. Pull Mixpanel events
    events = pull_events()
    print(f"{len(events):,} events | {events.phone_number.nunique():,} phones")

    # 2. Build per-customer features
    cust = pipeline.build_features(events)

    # 3. Pull historical lookback (today excluded)
    hist = pull_history()
    print(f"lookback rows (last {cfg.LOOKBACK_DAYS} days): {len(hist):,}")

    # 4. Pre-join knock-offs
    no_call_df, to_join = pipeline.apply_pre_join_rules(cust, hist)
    print(f"call: {len(to_join):,} | no_call: {len(no_call_df):,}")

    # 5. Journey lookup for the call candidates
    cj = pull_journey(to_join)
    print(f"journey rows: {len(cj):,}")

    # 6. Post-join knock-offs
    survivors, no_call_df = pipeline.apply_post_join_rules(to_join, cj, no_call_df)
    print(f"survivors: {len(survivors):,} | no_call: {len(no_call_df):,}")

    # 7. Score + band survivors
    call_df = pipeline.score_and_band(survivors)
    print(call_df["priority_level"].value_counts().to_string())

    # 8. Shape output
    base_ts = pd.Timestamp.now().floor("s")
    out_call, out_nc = pipeline.build_output(call_df, no_call_df, base_ts)
    print(f"call: {len(out_call):,} | no_call: {len(out_nc):,}")

    # 9. Write to telesales_dropoff — terminal step
    inserted = insert_rows(cfg.TELESALES_TABLE, out_call, out_nc, base_ts)
    print(f"inserted {inserted:,} rows")


if __name__ == "__main__":
    main()