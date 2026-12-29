"""Write the exact subsets used in the paper to data/derived/ so reviewers can inspect them.

Outputs (gzip CSV with header):
  gowalla_sf.csv.gz    San Francisco bounding-box subset (perturbation experiments)
  gowalla_poi.csv.gz   POI-recommendation subset after the activity filters
  gowalla_poi_split.csv.gz  same rows with a `split` column (train/test, per-user chronological 80/20)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_dp.data import load_sf_subset
from adaptive_dp.poi import prepare_poi_frame, chrono_split

root = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(root, "data", "loc-gowalla_totalCheckins.txt.gz"))
a = ap.parse_args()
out = os.path.join(root, "data", "derived")
os.makedirs(out, exist_ok=True)

sf = load_sf_subset(a.data)
sf.to_csv(os.path.join(out, "gowalla_sf.csv.gz"), index=False)
poi = prepare_poi_frame(sf)
poi.to_csv(os.path.join(out, "gowalla_poi.csv.gz"), index=False)
tr, te = chrono_split(poi)
tr = tr.assign(split="train"); te = te.assign(split="test")
import pandas as pd
pd.concat([tr, te], ignore_index=True).to_csv(os.path.join(out, "gowalla_poi_split.csv.gz"), index=False)
print(f"SF subset: {len(sf)} rows; POI subset: {len(poi)} rows (train {len(tr)}, test {len(te)}) -> {out}")
