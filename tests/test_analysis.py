from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from analysis import Trial, adjusted, contrast, decode, load, pair_score


def trial(rt):
    return Trial(True, "a", rt)


def test_same_stratum_expectation_by_enumeration():
    timings = [.2] * 6 + [.8, .9]
    d, count, actual = pair_score([trial(t) for t in timings] * 2)
    patterns = [sum(i + 1 in (a, b) for i in (a, b)) for a, b in combinations(range(8), 2)]
    expected = 2*np.mean(patterns) + (2/8)**2
    assert (count, actual) == (15, 2)
    assert d == pytest.approx(actual - expected)


def test_barrier_and_post_stop_filter():
    stop = Trial(False, "a")
    xs = [trial(.4 + .05*i) for i in range(8)]
    d, count, _ = pair_score(xs + [stop] + xs)
    assert count == 14
    assert pair_score(xs + [stop] + xs, skip_post_stop=True)[1] == 13
    assert np.isfinite(d)


def test_no_chronological_tie_break():
    assert pair_score([trial(.5)] * 16) == (0, 15, 0)
    assert pair_score([trial(.5)] * 14) == (0, 0, 0)


def test_cues_separate_and_clip():
    trials = [Trial(True, "a" if i % 2 else "b", .3 + (i // 2) * .05) for i in range(32)]
    d, n, observed = pair_score(trials)
    assert n == 31
    assert d == pytest.approx(observed - n * .25**2)
    assert pair_score([trial(.1)] + trials)[1] < n + 1


def test_stanford_sort_and_go_correctness():
    rows = [{"trialid": str(i), "gng_id": g, "cue_id": "1", "rt": ".3", "correctness": a}
            for i, g, a in [(3, "0", "0"), (1, "0", "1"), (2, "1", "1")]]
    out = decode(rows, True)
    assert [(t.go, t.rt if t.go else None) for t in out] == [(True, .3), (False, None), (True, None)]
    with pytest.raises(ValueError, match="Duplicated"):
        decode(rows + rows[:1], True)


def test_ucla_null_is_not_a_trial_but_stop_is():
    rows = [{"onset": str(i), "trial_type": v, "ReactionTime": ".5",
             "SubjectResponseCorrectness": "CorrectResponse"}
            for i, v in [(4, "GO"), (2, "NULL"), (1, "GO"), (3, "STOP")]]
    out = decode(rows, False)
    assert len(out) == 3 and not out[1].go


def test_welch_matches_independent_library():
    control, adhd = np.array([-.8, -1.1, 0, .1]), np.array([.1, .2, .5])
    result = contrast(control, adhd)
    check = stats.ttest_ind(adhd, control, equal_var=False)
    assert result["p"] == pytest.approx(check.pvalue)
    assert result["ci95_pp"] == pytest.approx(check.confidence_interval())


def test_rank_deficient_and_hash_fail_closed(tmp_path: Path):
    assert adjusted([(0, 12, "F", .1)] * 3 + [(1, 12, "M", .8)] * 3)["difference_pp"] is None
    archive = tmp_path / "fake"
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load(archive, "ds005899")


def test_exact_null_exhaustive_with_cross_stratum_edges_and_barriers():
    """Independent enumeration of the joint permutation space, not its formula."""
    from itertools import product

    # Each half contains eight eligible responses. A true stop, an incorrect
    # Go, and an out-of-range Go each interrupt physical adjacency.
    left = [trial(t) for t in [.3, .7, .4, .8, .45, .5, .55, .6]]
    right = [trial(t) for t in [.8, .3, .45, .5, .55, .6, .7, .4]]
    run = left[:4] + [Trial(False, "a"), Trial(True, "a")] + left[4:]
    run += right[:4] + [trial(.1), Trial(True, "a")] + right[4:]
    positions = [[0, 1, 2, 3, 6, 7, 8, 9], [10, 11, 12, 13, 16, 17, 18, 19]]
    eligible = set(positions[0] + positions[1])
    edges = [(i, i+1) for i in range(len(run)-1) if i in eligible and i+1 in eligible]
    slow = {1, 3, 10, 18}
    actual = sum(a in slow and b in slow for a, b in edges)
    all_counts = []
    for a, b in product(*(combinations(p, 2) for p in positions)):
        perm = set(a+b)
        all_counts.append(sum(i in perm and j in perm for i, j in edges))
    residual, count, observed = pair_score(run)
    assert (count, observed) == (len(edges), actual)
    assert residual == pytest.approx(actual - np.mean(all_counts))
    # The first eligible pair after an error is not a post-stop pair.
    assert pair_score(run, skip_post_stop=True)[1] == count


def test_post_stop_filter_distinguishes_stop_from_incorrect_go():
    responses = [trial(.3 + .05*i) for i in range(8)]
    stop, incorrect_go = Trial(False, "a"), Trial(True, "a")
    run = [stop] + responses + [incorrect_go, incorrect_go] + responses + [stop]
    assert pair_score(run)[1] == 14
    assert pair_score(run, skip_post_stop=True)[1] == 13
