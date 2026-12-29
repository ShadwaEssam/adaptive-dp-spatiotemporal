"""Download the SNAP Gowalla check-ins and print their SHA-256."""
import hashlib, os, sys, urllib.request

URL = "https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "loc-gowalla_totalCheckins.txt.gz")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
if not os.path.exists(OUT):
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, OUT)
h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
print("Saved", os.path.abspath(OUT), "\nSHA-256:", h)
