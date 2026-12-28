import numpy as np

from scripts.shortcut import add_history, read


def test_history_matches_brute_force(tmp_path):
    rng, lines = np.random.default_rng(0), []
    for _ in range(400):
        t, a, c = rng.integers(0, 60), rng.integers(0, 8), rng.integers(0, 4)
        lines.append(f"2022/09/01 00:{t:02d},1,A{a},2,B,{rng.random():.6f},C{c},1.0,C{c},"
                     f"{['ACH', 'Wire'][rng.integers(0, 2)]},{int(rng.random() < .1)}")
    (tmp_path / "x.csv").write_text("a,b,c,d,e,f,g,h,i,j,k\n" + "\n".join(lines + lines[:5]) + "\n")
    d = add_history(read(tmp_path / "x.csv"))
    assert len(d) == 400                       # exact duplicates are dropped
    rows = d.select("minute", "payer", "currency", "paid", "new").rows()
    for t, p, c, paid, new in rows:
        before = [r for r in rows if r[1] == p and r[0] < t]
        assert paid == bool(before)
        assert new == (c not in {r[2] for r in before})
