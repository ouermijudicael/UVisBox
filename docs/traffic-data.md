# Repository traffic archive

Traffic is stored in `traffic_data/traffic_YYYY.json`, one file per UTC year.
The workflow on `main` runs daily at midnight UTC and can also be triggered manually.
It updates this branch directly without writing daily snapshot files.

## Records and counts

Each file contains `days`, keyed by UTC activity date, with `views` and `clones`
records containing `count`, `uniques`, and `collected_at`. The latest successful
observation replaces earlier values for the same date and metric. Reprocessing
an observation never adds its counts again. Missing dates or metrics represent
unknown data, not confirmed zero activity.

`totals` sums recorded daily views and clones. Daily unique counts must not be
summed to claim yearly unique visitors or cloners. `latest_windows` holds only
the latest collected window totals, referrers, and popular paths for that
collection year. These overlapping window summaries are never added together.
January collections can refresh December records in the previous year's file.

## Collection and migration

The collector uses Python 3.13 and the Python standard library. Configure the
`UVisBox_TRAFFIC_TOKEN` Actions secret with permission to read repository traffic
(for example, a fine-grained PAT with repository Administration read access).
The workflow's `GITHUB_TOKEN` writes commits to this existing `traffic_data` branch.
Branch rules must permit those automated pushes.

On the first successful run, existing daily JSON snapshots and
`last_90_days_summary.json` are merged chronologically into yearly files and
removed after the yearly files have been written and read back. Git history
retains the original snapshots. No new daily snapshot files are created.
If an API request fails, the collection step fails before changing archive files.
Workflow runs are serialized; pushes never force overwrite other commits.

For an offline migration, run from the code checkout:

```sh
python .github/scripts/collect_traffic.py --data-dir /path/to/archive/traffic_data --repository ouermijudicael/UVisBox --migrate-only
```

The Actions run summary reports recorded yearly view and clone totals. The
archive does not reconstruct activity outside the collected API windows.
