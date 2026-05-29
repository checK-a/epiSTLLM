import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


DATASET_IDS = {
    "final": "ua7e-t2fy",
    "prelim": "mpgq-jmmr",
}
GITHUB_TARGET_URL = (
    "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/"
    "refs/heads/main/target-data/target-hospital-admissions.csv"
)
DEFAULT_COLUMNS = ["jurisdiction", "weekendingdate", "totalconfflunewadm"]


class CsvResponse:
    def __init__(self, content: bytes, url: str):
        self.content = content
        self.url = url

    @property
    def text(self) -> str:
        return self.content.decode("utf-8-sig")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Fetch CDC NHSN Weekly Hospital Respiratory Data for state-level "
            "confirmed influenza hospital admissions."
        )
    )
    parser.add_argument(
        "--source",
        type=str,
        default="nhsn",
        choices=["nhsn", "github"],
        help=(
            "Download from data.cdc.gov NHSN API or from the FluSight GitHub "
            "target-data CSV."
        ),
    )
    parser.add_argument(
        "--release",
        type=str,
        default="final",
        choices=sorted(DATASET_IDS),
        help="Use the official Friday final release or Wednesday preliminary release.",
    )
    parser.add_argument(
        "--source_url",
        type=str,
        default=None,
        help="Optional full CSV endpoint. If omitted, the endpoint is built from --source.",
    )
    parser.add_argument("--start_date", type=str, default=None, help="Inclusive YYYY-MM-DD lower bound.")
    parser.add_argument("--end_date", type=str, default=None, help="Inclusive YYYY-MM-DD upper bound.")
    parser.add_argument(
        "--jurisdictions",
        type=str,
        default=None,
        help="Optional comma-separated jurisdiction codes. Default pulls all jurisdictions.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="us_states_nhsn_flu_hosp_raw",
        help="Dataset directory name under output_root.",
    )
    parser.add_argument("--output_root", type=str, default="dataset", help="Root directory for raw files.")
    parser.add_argument(
        "--output_filename",
        type=str,
        default="nhsn_flu_hospital_raw.csv",
        help="Filename for the downloaded CSV.",
    )
    parser.add_argument("--limit", type=int, default=100000, help="Socrata row limit.")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--app_token",
        type=str,
        default=None,
        help=(
            "Optional Socrata app token. If omitted, DATA_CDC_GOV_APP_TOKEN or "
            "NHSN_API_KEY_ID is used when present."
        ),
    )
    return parser


def build_endpoint(source: str, release: str, source_url: str | None) -> str:
    if source_url:
        return source_url
    if source == "github":
        return GITHUB_TARGET_URL
    dataset_id = DATASET_IDS[release]
    return f"https://data.cdc.gov/resource/{dataset_id}.csv"


def build_where_clause(start_date: str | None, end_date: str | None, jurisdictions: str | None) -> str | None:
    clauses = []
    if start_date:
        clauses.append(f"weekendingdate >= '{start_date}T00:00:00'")
    if end_date:
        clauses.append(f"weekendingdate <= '{end_date}T23:59:59'")
    if jurisdictions:
        values = [item.strip().upper() for item in jurisdictions.split(",") if item.strip()]
        if values:
            quoted = ",".join(f"'{value}'" for value in values)
            clauses.append(f"jurisdiction in({quoted})")
    if not clauses:
        return None
    return " AND ".join(clauses)


def fetch_csv(endpoint: str, args) -> CsvResponse:
    if args.source == "github":
        headers = {"User-Agent": "EpiSTLLM-FluSight-GitHub-Fetch/1.0"}
        try:
            import requests

            response = requests.get(endpoint, timeout=args.timeout, headers=headers)
            response.raise_for_status()
            return CsvResponse(response.content, response.url)
        except ModuleNotFoundError:
            request = Request(endpoint, headers=headers)
            with urlopen(request, timeout=args.timeout) as response:
                return CsvResponse(response.read(), response.url)

    params = {
        "$select": ",".join(DEFAULT_COLUMNS),
        "$order": "weekendingdate,jurisdiction",
        "$limit": str(args.limit),
    }
    where_clause = build_where_clause(args.start_date, args.end_date, args.jurisdictions)
    if where_clause:
        params["$where"] = where_clause

    app_token = args.app_token or os.environ.get("DATA_CDC_GOV_APP_TOKEN") or os.environ.get("NHSN_API_KEY_ID")
    headers = {"User-Agent": "EpiSTLLM-NHSN-Flu-Fetch/1.0"}
    if app_token:
        headers["X-App-Token"] = app_token

    try:
        import requests

        response = requests.get(endpoint, params=params, timeout=args.timeout, headers=headers)
        response.raise_for_status()
        return CsvResponse(response.content, response.url)
    except ModuleNotFoundError:
        query = urlencode(params)
        separator = "&" if "?" in endpoint else "?"
        url = f"{endpoint}{separator}{query}"
        request = Request(url, headers=headers)
        with urlopen(request, timeout=args.timeout) as response:
            return CsvResponse(response.read(), response.url)


def count_csv_rows(csv_text: str) -> int:
    lines = [line for line in csv_text.splitlines() if line.strip()]
    return max(len(lines) - 1, 0)


def main():
    args = build_parser().parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be positive.")

    endpoint = build_endpoint(args.source, args.release, args.source_url)
    response = fetch_csv(endpoint, args)
    row_count = count_csv_rows(response.text)
    if row_count >= args.limit:
        raise RuntimeError(
            f"The Socrata response reached --limit={args.limit}; rerun with a larger limit "
            "to avoid silently truncating the dataset."
        )

    dataset_root = Path(args.output_root).resolve() / args.dataset_name
    raw_dir = ensure_dir(dataset_root / "raw")
    output_path = raw_dir / args.output_filename
    output_path.write_bytes(response.content)

    parsed = urlparse(endpoint)
    source_page_url = f"{parsed.scheme}://{parsed.netloc}/d/{Path(parsed.path).stem}" if parsed.netloc else None
    manifest = {
        "source_name": "CDC NHSN Weekly Hospital Respiratory Data",
        "source_kind": args.source,
        "source_release": args.release,
        "source_url": endpoint,
        "source_page_url": source_page_url,
        "request_url": response.url,
        "fetch_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_filename": output_path.name,
        "selected_columns": DEFAULT_COLUMNS,
        "selected_metric_definition": (
            "For source=nhsn: totalconfflunewadm = weekly total confirmed influenza "
            "new hospital admissions. For source=github: value = FluSight target "
            "weekly incident influenza hospital admissions."
        ),
        "date_filter": {"start_date": args.start_date, "end_date": args.end_date},
        "jurisdictions_filter": args.jurisdictions,
        "row_count": row_count,
    }
    with open(raw_dir / "fetch_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Downloaded {row_count} rows to: {output_path}")
    print(f"Saved manifest to: {raw_dir / 'fetch_manifest.json'}")


if __name__ == "__main__":
    main()
