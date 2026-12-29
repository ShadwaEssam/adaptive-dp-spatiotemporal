"""Loading the Gowalla check-ins (not distributed with this repository)."""
import pandas as pd
from . import config as C

COLUMNS = ['user_id', 'timestamp', 'latitude', 'longitude', 'location_id']


def load_sf_subset(path, chunksize=50000):
    """Stream loc-gowalla_totalCheckins.txt.gz and keep the San Francisco bounding box."""
    chunks = []
    for chunk in pd.read_csv(path, compression='gzip', header=None, sep='\t',
                             names=COLUMNS, chunksize=chunksize):
        chunk = chunk.dropna(subset=['latitude', 'longitude'])
        chunk = chunk[
            (chunk['longitude'] >= C.SF_LON_MIN) & (chunk['longitude'] <= C.SF_LON_MAX) &
            (chunk['latitude'] >= C.SF_LAT_MIN) & (chunk['latitude'] <= C.SF_LAT_MAX)
        ]
        if not chunk.empty:
            chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)
