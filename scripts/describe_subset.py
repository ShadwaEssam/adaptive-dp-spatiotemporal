"""Print the sizes of the derived subsets so they can be compared with the paper."""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_dp import config as C
from adaptive_dp.data import load_sf_subset
from adaptive_dp.poi import prepare_poi_frame, chrono_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "loc-gowalla_totalCheckins.txt.gz"))
a = ap.parse_args()
sf = load_sf_subset(a.data)
print(f"San Francisco subset: {len(sf)} records")
poi = prepare_poi_frame(sf)
tr, te = chrono_split(poi)
print(f"POI subset: {len(poi)} records, {poi['user_id'].nunique()} users, {poi['location_id'].nunique()} POIs; "
      f"train {len(tr)}, test {len(te)}")
