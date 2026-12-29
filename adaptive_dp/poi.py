"""Time-aware Top-N POI recommendation from (noisy) per-user, per-time-slot visit counters."""
from collections import defaultdict, Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from . import config as C


def hour_to_slot(hh):
    if 0 <= hh < 7:
        return 0
    if 7 <= hh < 9:
        return 1
    if 9 <= hh < 12:
        return 2
    if 12 <= hh < 14:
        return 3
    if 14 <= hh < 18:
        return 4
    return 5


def prepare_poi_frame(df):
    """Activity filters (>=10 events per user, >=5 visits per POI) and the 42 weekly time slots."""
    df = df.dropna(subset=['latitude', 'longitude', 'timestamp', 'user_id', 'location_id']).copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df = df.dropna(subset=['timestamp'])
    uc = df['user_id'].value_counts()
    df = df[df['user_id'].isin(uc[uc >= C.MIN_EVENTS_PER_USER].index)].copy()
    pc = df['location_id'].value_counts()
    df = df[df['location_id'].isin(pc[pc >= C.MIN_VISITS_PER_POI].index)].copy()
    h = df['timestamp'].dt.hour
    d = df['timestamp'].dt.weekday
    df['week_slot_42'] = (d * 6 + h.apply(hour_to_slot)).astype('int16')
    return df.reset_index(drop=True)


def chrono_split(df, test_fraction=C.TEST_FRACTION):
    """Per user: the last `test_fraction` of check-ins (by time) are the test set."""
    tr, te = [], []
    for _, g in df.groupby('user_id', sort=False):
        g = g.sort_values('timestamp')
        t = max(1, int(round(len(g) * test_fraction)))
        a, b = g.iloc[:-t], g.iloc[-t:]
        if len(a) > 0 and len(b) > 0:
            tr.append(a); te.append(b)
    return pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)


def build_counts_clean(train_df):
    usc, sc, gc = defaultdict(Counter), defaultdict(Counter), Counter()
    for u, s, p in zip(train_df['user_id'].values, train_df['week_slot_42'].values, train_df['location_id'].values):
        usc[(int(u), int(s))][int(p)] += 1
        sc[int(s)][int(p)] += 1
        gc[int(p)] += 1
    return usc, sc, gc


def build_counts_dp(user_slot_counts_clean, slot_counts_clean, global_counts_clean, eps_by_user_slot, seed):
    """Laplace noise (scale 1/eps) on each user-slot counter; slot and global counters stay clean."""
    rng = np.random.default_rng(seed)
    usc = defaultdict(Counter)
    for (u, s), cnts in user_slot_counts_clean.items():
        eps_us = max(float(eps_by_user_slot.get((u, s), 1.0)), 1e-3)
        for poi, c in cnts.items():
            nc = c + rng.laplace(0.0, 1.0 / eps_us)
            if nc > 0:
                usc[(u, s)][poi] = nc
    return usc, {s: c.copy() for s, c in slot_counts_clean.items()}, global_counts_clean.copy()


def make_recommender(user_slot_counts, slot_counts, global_counts, N):
    global_top = tuple(p for p, _ in global_counts.most_common())
    slot_top = {s: tuple(p for p, _ in c.most_common()) for s, c in slot_counts.items()}

    @lru_cache(maxsize=200_000)
    def user_slot_top(u, s):
        return tuple(p for p, _ in user_slot_counts.get((u, s), Counter()).most_common())

    @lru_cache(maxsize=200_000)
    def rec_for_slot(u, s):
        seen, out = set(), []
        for source in (user_slot_top(u, s), slot_top.get(s, ()), global_top):
            for p in source:
                if p not in seen:
                    out.append(p); seen.add(p)
                    if len(out) >= N:
                        return tuple(out)
        return tuple(out)
    return rec_for_slot


def evaluate_topN(test_df, N, user_slot_counts, slot_counts, global_counts):
    """Mean precision, recall, F1 @N over users; per user the recommendations of all test slots are pooled."""
    rec = make_recommender(user_slot_counts, slot_counts, global_counts, N)
    metrics = []
    for uid, g in test_df.groupby('user_id'):
        items = set(g['location_id'].astype(int).tolist())
        if not items:
            continue
        union = set()
        for s in g['week_slot_42'].astype(int).unique():
            union.update(rec(int(uid), int(s)))
        if not union:
            continue
        hits = len(union & items)
        p, r = hits / N, hits / max(1, len(items))
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        metrics.append((p, r, f1))
    if not metrics:
        return 0.0, 0.0, 0.0, 0
    m = np.array(metrics)
    return float(m[:, 0].mean()), float(m[:, 1].mean()), float(m[:, 2].mean()), len(metrics)
