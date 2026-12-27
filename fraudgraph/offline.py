"""Features for reviewing transactions after the fact: they may look at later transactions.

NOT usable at the moment of payment. The rows are cut into consecutive parts (training,
validation, test) and a transaction sees every transaction up to the end of its own part, never a
later part and never a label. This is the setting of offline methods such as ExSTraQt.
"""
import numpy as np

from .groups import GROUPS, RISK, _chain, _components, group_features, group_risk_features
from .windows import WINDOWS, STATS, _views, pattern_features, risk_features, window_blocks

N_WINDOW = 4 * len(WINDOWS) * len(STATS)


def mirror(df):
    """The same transactions with time running backwards, so that 'earlier' means 'later'."""
    d = df.iloc[::-1].reset_index(drop=True)
    d["minute"] = df["minute"].max() - d["minute"]
    return d


def by_part(df, cuts, make):
    """Stack make(rows up to the end of the part)[rows of the part] over the parts."""
    out = None
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        F = make(df.iloc[:hi])
        if out is None:
            out = np.empty((cuts[-1], F.shape[1]), np.float32)
        out[lo:hi] = F[lo:hi]
        del F
    return out


def later_windows(df, train, cuts, out):
    """Window features of the transactions after each one, written into the array out."""
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        j = 0
        for block, _ in window_blocks(mirror(df.iloc[:hi]), train[:hi][::-1]):
            out[lo:hi, j:j + block.shape[1]] = block[::-1][lo:hi]
            j += block.shape[1]


def _shapes(d, train):
    end = d["minute"].max() - d["minute"].to_numpy()
    return np.column_stack([
        pattern_features(mirror(d))[0][::-1],                       # patterns that follow
        pattern_features(d, windows=(2880, 11520), ahead=1440)[0],  # patterns on both sides
        group_features(d, train[:len(d)], ahead=True)[0],
        np.minimum(end, 2880)]).astype(np.float32)                  # how much 'later' is visible


def shape_features(df, train, cuts):
    return by_part(df, cuts, lambda d: _shapes(d, train))


def _risks(d, train, score):
    s, back = score[:len(d)], mirror(d)
    src, dst, t, out, _ = _views(back)
    ach, rs = (back["format"] == "ACH").to_numpy(), s[::-1].copy()
    parts = [risk_features(back, rs)[::-1],
             group_risk_features(d, train[:len(d)], s, ahead=True)[0],
             # where the money goes next: the payee's later payments
             np.column_stack(_chain(*out, dst, t, ach, rs, 2880))[::-1]]
    parts += [_components(src, dst, t, rs, cut, len(out[0]) - 1)[::-1] for cut in (0.1, 0.4)]
    return np.hstack(parts)


def later_risk_features(df, train, score, cuts):
    score = np.asarray(score, np.float32)
    return by_part(df, cuts, lambda d: _risks(d, train, score))


N_BACK = 40                                 # columns of risk_features
GROUP_RISK = slice(N_BACK, N_BACK + len(GROUPS) * len(RISK))
