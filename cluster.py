import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from hmmlearn.hmm import GaussianHMM

K = 9
SEED = 42


def prepare(feat: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(index=feat.index)
    X["off_bottom"] = feat["off_bottom"]
    X["drill_rate"] = np.log1p(feat["drill_rate"] * 60)
    X["trip_rate"] = np.sign(feat["trip_rate"]) * np.log1p(feat["trip_rate"].abs())
    X["flow"] = np.log1p(feat["flow"])
    X["rotor"] = np.log1p(feat["rotor"])
    X["slips_open"] = feat["slips_open"]
    X["block_std"] = np.log1p(feat["block_std"])
    X["bit_depth"] = feat["bit_depth"]
    X["hook_empty"] = feat["hook_empty"]
    X["block_speed"] = np.log1p(feat["block_speed"])
    return StandardScaler().fit_transform(X), list(X.columns)


def mode_filter(labels: np.ndarray, time: pd.Series, win: str = "60s") -> np.ndarray:
    oh = pd.DataFrame(np.eye(K)[labels], index=pd.DatetimeIndex(time))
    votes = oh.rolling(win, center=True, min_periods=1).sum().to_numpy()
    return votes.argmax(1)


def merge_short(labels: np.ndarray, time: pd.Series, min_sec: float = 120) -> np.ndarray:
    t = (time - time.iloc[0]).dt.total_seconds().to_numpy()
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = list(np.r_[0, change]); ends = list(np.r_[change, len(labels)])
    lab = [labels[s] for s in starts]
    dur = lambda i: t[ends[i] - 1] - t[starts[i]] + 1
    while len(lab) > 1:
        d = [dur(i) for i in range(len(lab))]
        i = int(np.argmin(d))
        if d[i] >= min_sec:
            break
        if i == 0: j = 1
        elif i == len(lab) - 1: j = i - 1
        else: j = i - 1 if d[i - 1] >= d[i + 1] else i + 1
        lab[i] = lab[j]
        k = 0
        while k < len(lab) - 1:
            if lab[k] == lab[k + 1]:
                ends[k] = ends[k + 1]
                del lab[k + 1], starts[k + 1], ends[k + 1]
            else:
                k += 1
    out = np.empty_like(labels)
    for l, s, e in zip(lab, starts, ends):
        out[s:e] = l
    return out


def smooth(labels, time, win="60s", min_sec=120):
    return merge_short(mode_filter(labels, time, win), time, min_sec)


def segments_stats(lab, time):
    change = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, change]; ends = np.r_[change, len(lab)]
    t = (time - time.iloc[0]).dt.total_seconds().to_numpy()
    dur = t[ends - 1] - t[starts] + 1
    return len(starts), float(np.median(dur))


def internal_metrics(X, lab, n=20000):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), n, replace=False)
    return silhouette_score(X[idx], lab[idx]), davies_bouldin_score(X, lab)


def fit_kmeans(X, seed=SEED):
    return KMeans(K, n_init=100, random_state=seed).fit(X)


def fit_gmm(X, seed=SEED):
    return GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed).fit(X)


def fit_hmm(X, chunks, init_means, seed=SEED):
    lengths = pd.Series(chunks).groupby(chunks).size().loc[np.unique(chunks)].to_list()
    hmm = GaussianHMM(K, covariance_type="diag", min_covar=1e-2, n_iter=50, random_state=seed,
                      init_params="stc", params="stmc")
    hmm.means_ = init_means
    hmm.fit(X, lengths)
    return hmm, lengths
