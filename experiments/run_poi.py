"""POI recommendation: clean vs adaptive vs fixed-at-mean vs fixed-at-eps_max, 30 seeds (paper Section 4.8)."""
from common import base_parser
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from adaptive_dp import config as C
from adaptive_dp.data import COLUMNS
from adaptive_dp.signals import compute_signals
from adaptive_dp.mechanism import eps_i_from_combined
from adaptive_dp.poi import (prepare_poi_frame, chrono_split, build_counts_clean, build_counts_dp, evaluate_topN)

a = base_parser(__doc__).parse_args()
raw = pd.read_csv(a.data, compression='gzip', header=None, sep='\t', names=COLUMNS)
raw = raw[(raw['longitude'] >= C.SF_LON_MIN) & (raw['longitude'] <= C.SF_LON_MAX) &
          (raw['latitude'] >= C.SF_LAT_MIN) & (raw['latitude'] <= C.SF_LAT_MAX)]
df = prepare_poi_frame(raw)
print(f"After filters: {df.shape}, users={df['user_id'].nunique()}, POIs={df['location_id'].nunique()}")

nd, wk, _ = compute_signals(df, C.PRIMARY_LAT, C.PRIMARY_LON, chunk_size=20000)  # chunk size used for the reported POI results
df['epsilon_dynamic'] = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
train, test = chrono_split(df)
print(f"Train {train.shape}, test {test.shape}")

usc, sc, gc = build_counts_clean(train)
eps_ad = train.groupby(['user_id', 'week_slot_42'])['epsilon_dynamic'].mean()
mean_eps = eps_ad.mean()
eps_fm, eps_fc = eps_ad.copy(), eps_ad.copy()
eps_fm[:] = mean_eps
eps_fc[:] = C.EPS_MAX
Pc, Rc, Fc, _ = evaluate_topN(test, C.TOP_N, usc, sc, gc)
print(f"Clean: P={Pc:.4f} R={Rc:.4f} F1={Fc:.4f}; adaptive mean eps={mean_eps:.4f}")

res = {k: [] for k in ('ours', 'fixed_mean', 'fixed_ceiling')}
for seed in C.SEEDS:
    for k, e in (('ours', eps_ad), ('fixed_mean', eps_fm), ('fixed_ceiling', eps_fc)):
        res[k].append(evaluate_topN(test, C.TOP_N, *build_counts_dp(usc, sc, gc, e, seed))[2])
for k, v in res.items():
    print(f"  {k:<14} F1@{C.TOP_N} = {np.mean(v):.4f} +/- {np.std(v):.6f}")
print(f"paired t-test vs adaptive: fixed@mean p={ttest_rel(res['fixed_mean'], res['ours'])[1]:.4g}, "
      f"fixed@ceiling p={ttest_rel(res['fixed_ceiling'], res['ours'])[1]:.4g}")
