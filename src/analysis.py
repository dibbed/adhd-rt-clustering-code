"""Estimate local clustering of slow correct go responses, not mental states."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
from scipy import stats

PINS = {
    "ds005899": ("85e3e0618c3823183d07233f6ec6693163240371",
                 "9dd5aec8ab11725721167b6dc872e7f0066e70f8ca1478260a6cc3a43c399162"),
    "ds000030": ("4070b6eea231517bfeff42527a46d9d166ac4e13",
                 "8e7584eb59b9f009004546ecb8a1a323698511fafaa69aee07290afc20aade03"),
}


@dataclass(frozen=True)
class Trial:
    go: bool
    cue: str
    rt: float | None = None  # Only correct go responses have an RT.


def pair_score(
    trials: list[Trial], q: float = .75, skip_post_stop: bool = False
) -> tuple[float, int, int]:
    """Return observed-minus-expected events, number of edges, and observed events."""
    groups: dict[tuple[int, str], list[int]] = defaultdict(list)
    for i, t in enumerate(trials):
        if t.go and t.rt is not None and .15 <= t.rt <= 1.5:
            groups[(int(i >= len(trials) // 2), t.cue)].append(i)
    cell: dict[int, tuple[int, str]] = {}
    slow: set[int] = set()
    sizes: dict[tuple[int, str], tuple[int, int]] = {}
    for key, idx in groups.items():
        if len(idx) < 8:
            continue
        rt = [trials[i].rt for i in idx]
        threshold = np.quantile(rt, q, method="linear")
        late = {i for i in idx if trials[i].rt > threshold}
        slow.update(late)
        sizes[key] = (len(idx), len(late))
        cell.update((i, key) for i in idx)
    expected = []
    observed = 0
    for i in range(len(trials) - 1):
        a, b = cell.get(i), cell.get(i + 1)
        if a is None or b is None or (skip_post_stop and i and not trials[i - 1].go):
            continue
        n, k = sizes[a]
        m, j = sizes[b]
        expected.append(k * (k - 1) / (n * (n - 1)) if a == b else k * j / (n * m))
        observed += i in slow and i + 1 in slow
    return observed - math.fsum(expected), len(expected), observed


def number(value: str | None) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def records(tar: tarfile.TarFile, name: str) -> list[dict[str, str]]:
    f = tar.extractfile(name)
    if f is None:
        raise ValueError(f"Missing regular file: {name}")
    with io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def decode(rows: list[dict[str, str]], stanford: bool) -> list[Trial]:
    if stanford:
        if len({int(r["trialid"]) for r in rows}) != len(rows):
            raise ValueError("Duplicated Stanford trial IDs")
        if any(r["gng_id"] not in {"0", "1"} for r in rows):
            raise ValueError("Unknown Stanford trial code")
        return [Trial(r["gng_id"] == "0", r["cue_id"],
                      number(r["rt"]) if r["correctness"] == "1" else None)
                for r in sorted(rows, key=lambda x: int(x["trialid"]))]
    if any(r["trial_type"] not in {"GO", "STOP", "NULL"} for r in rows):
        raise ValueError("Unknown UCLA trial code")
    return [Trial(r["trial_type"] == "GO", "all",
                  number(r["ReactionTime"]) if r["SubjectResponseCorrectness"] == "CorrectResponse" else None)
            for r in sorted(rows, key=lambda x: float(x["onset"])) if r["trial_type"] != "NULL"]


def load(
    archive: Path, accession: str
) -> tuple[list[tuple[int, float | None, str, list[list[Trial]]]], list[dict]]:
    expected = PINS[accession][1]
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Archive SHA-256 differs: {accession}")
    stanford = accession == "ds005899"
    flow = [{"metadata": 0, "required_files": 0}, {"metadata": 0, "required_files": 0}]
    out = []
    with tarfile.open(archive, "r:gz") as t:
        all_paths = t.getnames()
        metadata = next(p for p in all_paths if p.endswith("/participants.tsv"))
        paths = {p.rsplit("/", 1)[-1]: p for p in all_paths if "/func/" in p and
                 re.search(r"_task-(csst_run-\d+|stopsignal)_events\.tsv$", p)}
        seen = set()
        for row in records(t, metadata):
            pid = row["participant_id"]
            if pid in seen:
                raise ValueError("Duplicate participant ID")
            seen.add(pid)
            group = {"0": 0, "1": 1}.get(row["ADHD"]) if stanford else {
                "ADHD": 1, "CONTROL": 0}.get(row["diagnosis"])
            if group is None:
                continue
            flow[group]["metadata"] += 1
            if stanford:
                r1, r2 = int(row["runid1"]), int(row["runid2"])
                if r1 == r2:
                    raise ValueError("Duplicate author-selected run")
                filenames = [f"{pid}_task-csst_run-{r:02}_events.tsv" for r in (r1, r2)]
            else:
                filenames = [f"{pid}_task-stopsignal_events.tsv"]
            if any(k not in paths for k in filenames):
                continue
            flow[group]["required_files"] += 1
            age = number(row["Age" if stanford else "age"])
            sex = row["Gender" if stanford else "gender"].strip()
            out.append((group, age, sex, [decode(records(t, paths[n]), stanford) for n in filenames]))
    return out, flow


def contrast(xs: np.ndarray, ys: np.ndarray) -> dict:
    """Welch interval, ADHD minus comparison, at the participant level."""
    if min(len(xs), len(ys)) < 3:
        return {"difference_pp": None}
    v = [float(x.var(ddof=1) / len(x)) for x in (xs, ys)]
    delta = float(ys.mean() - xs.mean())
    if not sum(v):
        return {"difference_pp": delta, "ci95_pp": None, "p": None}
    se = math.sqrt(sum(v))
    df = sum(v)**2 / sum(z**2 / (len(x) - 1) for z, x in zip(v, (xs, ys)))
    half = float(stats.t.ppf(.975, df)) * se
    return {"difference_pp": delta, "ci95_pp": [delta-half, delta+half],
            "p": float(2 * stats.t.sf(abs(delta/se), df))}


def adjusted(rows: list[tuple]) -> dict:
    """Age/sex-adjusted linear association with HC3 uncertainty."""
    rows = [r for r in rows if r[1] is not None and r[2].lower() not in {"", "n/a", "nan", "unknown"}]
    cats = sorted({r[2] for r in rows})
    groups = [sum(r[0] == g for r in rows) for g in (0, 1)]
    if not rows or min(groups) < 3:
        return {"n": len(rows), "difference_pp": None}
    x = np.array([[1, r[0], r[1], *(int(r[2] == c) for c in cats[1:])] for r in rows])
    y = np.array([r[3] for r in rows])
    n, p = x.shape
    if n <= p or np.linalg.matrix_rank(x) < p:
        return {"n": n, "difference_pp": None}
    pinv = np.linalg.pinv(x)
    b = pinv @ y
    h = np.sum(x * pinv.T, axis=1)
    if np.any(h > .999999):
        return {"n": n, "difference_pp": None}
    res = (y - x @ b) / (1 - h)
    se = float(np.sqrt(np.sum((pinv[1] * res) ** 2)))
    delta = float(b[1])
    half = float(stats.t.ppf(.975, n - p)) * se
    return {"n": n, "difference_pp": delta, "ci95_pp": [delta-half, delta+half]}


def analyze(archive: Path, accession: str) -> dict:
    people, flow = load(archive, accession)
    out = {"flow": dict(zip(["comparison", "ADHD"], flow))}
    for key, q, skip in [("primary", .75, False), ("q80", .8, False), ("no_post_stop", .75, True)]:
        rows, contexts, per_run = [], [[], []], []
        for g, age, sex, runs in people:
            scores = [pair_score(r, q, skip) for r in runs]
            n = sum(b for _, b, _ in scores)
            if n < 40:
                continue
            rows.append((g, age, sex, 100 * sum(a for a, _, _ in scores) / n))
            go = [t for run in runs for t in run if t.go]
            rt = [t.rt for t in go if t.rt is not None and .15 <= t.rt <= 1.5]
            contexts[g].append((n, 1000 * median(rt), len(rt) / len(go)))
            if len(scores) == 2 and min(b for _, b, _ in scores) >= 20:
                per_run.append(tuple(100 * a/b for a, b, _ in scores))
        by_group = [np.array([r[3] for r in rows if r[0] == g]) for g in (0, 1)]
        out[key] = contrast(*by_group)
        out[key]["groups"] = {
            label: {"n": len(x), "mean_pp": float(x.mean()) if len(x) else None,
                    "sd_pp": float(x.std(ddof=1)) if len(x) > 1 else None}
            for label, x in zip(["comparison", "ADHD"], by_group)
        }
        if key == "primary":
            out["adjusted"] = adjusted(rows)
            out["context"] = {
                label: dict(zip(["median_edges", "median_of_median_rt_ms", "median_valid_go_fraction"],
                                np.median(c, axis=0).tolist())) if c else {}
                for label, c in zip(["comparison", "ADHD"], contexts)
            }
            if len(per_run) >= 3:
                r = stats.pearsonr(*zip(*per_run))
                ci = r.confidence_interval()
                out["run_correspondence"] = {
                    "n": len(per_run), "r": float(r.statistic) if math.isfinite(r.statistic) else None,
                    "ci95": [float(x) if math.isfinite(x) else None for x in ci]
                }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = {tag: analyze(args.data / f"{tag}.tar.gz", tag) for tag in PINS}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
