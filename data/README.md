# Cleaned powerlifting attempt data: `openipf_attempts_cleaned.parquet`

3,374,137 rows, one per 2nd or 3rd attempt on squat, bench or deadlift. 31 columns. The data come from the OpenIPF bulk CSV dated 2026-11-28 and were built by `code/build_dataset.py`.

Open it in Python with `pd.read_parquet("data/openipf_attempts_cleaned.parquet")` (needs `pyarrow`), or in R with `arrow::read_parquet()`.

| Column | Meaning |
|---|---|
| `entry_id` | ID of the lifter's meet entry; several attempt rows share it |
| `Name` | Lifter (OpenPowerlifting name, with `#n` for lifters who share a name). Use this to split by lifter. |
| `Date`, `Federation`, `MeetName` | Meet identifiers |
| `Sex`, `Equipment`, `Age`, `BodyweightKg` | Lifter profile at this meet. Age is missing for about 15% of rows; a `.5` age means "n or n+1". |
| `Tested` | Yes/No (99.96% Yes, so it isn't used as a feature) |
| `lift` | Squat, Bench or Deadlift |
| `attempt` | 2 or 3 |
| **`made`** | **Target: 1 = good lift, 0 = missed** |
| `weight_kg` | Weight of this attempt |
| `prev_weight_kg`, `prev_made` | Previous attempt on this lift (weight; 1 = made) |
| `opener_kg`, `opener_made` | First attempt on this lift |
| `jump_kg`, `jump_pct` | Increase over the previous attempt (kg, and % of the previous weight) |
| `prev_jump_pct` | For 3rd attempts, the jump from attempt 1 to 2 (%). Blank for 2nd attempts. |
| `misses_earlier_lifts` | Misses on lifts earlier in this meet (squat before bench before deadlift) |
| `bombed_earlier_lift` | 1 if an earlier lift in this meet had no successful attempt |
| `n_prior_meets`, `days_since_last` | Lifter's number of earlier meets, and days since the last one (any event) |
| `prior_best_kg`, `pct_prior_best` | Lifter's best on this lift at any earlier meet, and this attempt as % of it. Blank for about 32% of rows (no earlier best). |
| `prior_attempts`, `prior_make_rate` | Lifter's 2nd/3rd attempts at earlier meets in this table, and the share made |
| `rel_bw` | `weight_kg` ÷ `BodyweightKg` |
| `year` | Meet year |

Every feature uses only information available before the attempt.

## How it was cleaned
Starting from the raw OpenIPF file (1,544,323 entries), the cleaning steps were:
- remove duplicate division entries; keep full-power (SBD) meets from 2010 onward, raw or single-ply, men's or women's categories;
- remove no-shows and doping disqualifications; keep entries with attempt-by-attempt data;
- drop 2,786 entries duplicated with conflicting numbers and 14 lifts whose reported best didn't match their attempts;
- reshape to one row per 2nd/3rd attempt;
- drop 3 attempts lighter than the previous one, 12,159 jumps over 25% (typos), and 1,248 rows with impossible weights or bodyweights.

Source: OpenPowerlifting project, https://www.openpowerlifting.org (OpenIPF bulk CSV, 2026-11-28). The data are in the public domain.
The file is Parquet with zstd compression (79 MB), to stay under GitHub's 100 MB per-file limit.
