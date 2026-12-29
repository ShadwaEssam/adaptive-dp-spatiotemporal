# Data

All experiments use one public dataset: the Gowalla check-ins from the Stanford SNAP collection
(Cho, Myers and Leskovec, KDD 2011). The raw file is **not** stored in this repository; it is
downloaded from the original source so that it is exactly the data the paper used.

| File | Source | Used for |
|---|---|---|
| `loc-gowalla_totalCheckins.txt.gz` | https://snap.stanford.edu/data/loc-gowalla.html | everything |

Columns (tab-separated, no header): `user_id, timestamp, latitude, longitude, location_id`.

## Get it

```bash
python scripts/download_gowalla.py            # saves to data/loc-gowalla_totalCheckins.txt.gz
```

or download it manually from the SNAP page above and pass its path with `--data`.

## What the code derives from it

* **San Francisco subset** (perturbation experiments): rows inside lon [-122.52, -122.36],
  lat [37.70, 37.84]. `python scripts/describe_subset.py` prints its size (the paper reports 151,950 records).
* **POI recommendation subset**: the same bounding box, then users with at least 10 check-ins and POIs with at
  least 5 visits, then a per-user chronological 80/20 split (the paper reports 127,268 records, 2,263 users,
  5,556 POIs, 101,814 train and 25,454 test). The same script prints these counts.

## Derived subsets for inspection

`python scripts/export_subsets.py` writes the exact subsets to `data/derived/` (San Francisco subset, POI subset,
and the POI subset with its train/test split). They are derived from the public SNAP file and are provided only
so reviewers can inspect the data used; the original dataset's terms apply to them.

No other dataset is used.
