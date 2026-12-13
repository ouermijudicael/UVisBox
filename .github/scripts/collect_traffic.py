"""Collect traffic directly into yearly files; migrate legacy snapshots once."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def instant(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def merge(years, snapshot, repository):
    if snapshot["repository"] != repository:
        raise ValueError("Repository mismatch")
    collected = snapshot["timestamp"]
    data = snapshot["data"]

    def year_file(year):
        document = years.setdefault(year, {
            "schema_version": 1, "repository": repository, "year": int(year),
            "days": {}, "totals": {}, "latest_windows": {},
        })
        if document["repository"] != repository or document["schema_version"] != 1:
            raise ValueError("Incompatible yearly file")
        return document

    for metric in ("views", "clones"):
        response = data.get(metric, {})
        if "error" in response:
            continue
        for record in response.get(metric, []):
            day = instant(record["timestamp"]).astimezone(timezone.utc).date().isoformat()
            document = year_file(day[:4])
            daily = document["days"].setdefault(day, {})
            previous = daily.get(metric)
            if previous is None or instant(collected) > instant(previous["collected_at"]):
                count, uniques = record["count"], record["uniques"]
                if not all(type(v) is int and v >= 0 for v in (count, uniques)) or uniques > count:
                    raise ValueError("Invalid traffic counts")
                daily[metric] = {"count": count, "uniques": uniques, "collected_at": collected}

    # These endpoints describe overlapping windows, not dated daily activity.
    document = year_file(instant(collected).astimezone(timezone.utc).strftime("%Y"))
    for metric in ("views", "clones", "referrers", "popular_paths"):
        response = data.get(metric)
        if response is None or isinstance(response, dict) and "error" in response:
            continue
        previous = document["latest_windows"].get(metric)
        if previous is None or instant(collected) > instant(previous["collected_at"]):
            # Daily series already live in days; retain only window totals here.
            value = {k: response[k] for k in ("count", "uniques")} if metric in ("views", "clones") else response
            document["latest_windows"][metric] = {"collected_at": collected, "data": value}


def save(years, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for year, document in sorted(years.items()):
        document["totals"] = {
            metric: sum(day.get(metric, {}).get("count", 0) for day in document["days"].values())
            for metric in ("views", "clones")
        }
        observations = [v["collected_at"] for day in document["days"].values() for v in day.values()]
        observations += [v["collected_at"] for v in document["latest_windows"].values()]
        document["last_updated"] = max(observations, key=instant)
        target = directory / f"traffic_{year}.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(target)
        if read_json(target) != document:
            raise ValueError(f"Failed to verify {target}")


def update(directory, repository, snapshot=None):
    years = {p.stem[-4:]: read_json(p) for p in directory.glob("traffic_[0-9][0-9][0-9][0-9].json")}
    legacy = sorted(directory.glob("traffic_????-??-??.json"))
    snapshots = [read_json(p) for p in legacy]
    summary = directory / "last_90_days_summary.json"
    if summary.exists():
        old = read_json(summary)
        snapshots.append({"repository": old["repository"], "timestamp": old["last_updated"], "data": old["latest_data"]})
    if snapshot is not None:
        snapshots.append(snapshot)
    for item in sorted(snapshots, key=lambda item: instant(item["timestamp"])):
        merge(years, item, repository)
    save(years, directory)
    # Only remove source snapshots after every yearly file was written and read back.
    for path in legacy + ([summary] if summary.exists() else []):
        path.unlink()
    return years


def collect(repository):
    token = os.environ.get("TRAFFIC_TOKEN")
    if not token:
        raise ValueError("Configure UVisBox_TRAFFIC_TOKEN with repository traffic read permission")
    data = {}
    # Fail before writing anything if any endpoint fails; never store an API error as data.
    for metric, endpoint in (("views", "views?per=day"), ("clones", "clones?per=day"),
                             ("referrers", "popular/referrers"), ("popular_paths", "popular/paths")):
        request = Request(f"https://api.github.com/repos/{repository}/traffic/{endpoint}", headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "UVisBox-traffic-collector",
        })
        with urlopen(request, timeout=60) as response:
            data[metric] = json.load(response)
    return {"repository": repository, "timestamp": datetime.now(timezone.utc).isoformat(), "data": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--migrate-only", action="store_true")
    args = parser.parse_args()
    snapshot = None if args.migrate_only else collect(args.repository)
    years = update(args.data_dir, args.repository, snapshot)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("## Repository traffic\n\n")
            for year, data in sorted(years.items()):
                stream.write(f"- {year}: {data['totals']['views']} views, {data['totals']['clones']} clones\n")
            stream.write("\nTotals cover recorded days; daily uniques are not yearly unique people.\n")
