import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument('--data', required=True, help='path to loc-gowalla_totalCheckins.txt.gz (SNAP)')
    return ap
