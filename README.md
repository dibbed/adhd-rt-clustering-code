# Context-conditioned reaction-time clustering

A small, reproducible Python research utility for quantifying the local
adjacency of relatively slow, correct Go responses. This software-only
release is not a published paper, validated diagnostic instrument, or
measurement of a person's mental state.

## Method

Within each run half and task cue, a valid observation is a correct Go
response with reaction time between 150 and 1,500 milliseconds. Strata
with fewer than eight valid observations are excluded. Responses strictly
above the within-stratum 75th percentile are marked slow. Only genuinely
adjacent valid trial positions contribute edges; errors, missing responses
and Stop trials are barriers. The reference expectation holds the number
of slow responses fixed in each stratum.

The scorer returns observed minus expected slow-slow edges, the number
of eligible edges, and observed slow-slow edges. A positive residual is
not evidence by itself of ADHD, mind wandering, or a particular mechanism.

## Install and test

Requires Python 3.12.

```sh
python -m pip install ".[test]"
python -m pytest -q
```

## Synthetic example

```python
from analysis import Trial, pair_score

times = [.3, .31, .29, .32, .33, .34, .8, .9] * 2
trials = [Trial(True, "all", rt) for rt in times]
residual, edges, observed = pair_score(trials)
score = 100 * residual / edges if edges else None
print(score)
```

RT values are in seconds. The example is fabricated; no participant data
are included.

## Optional analysis of independently hosted public data

The optional source adapter and downloader support two fixed public
OpenNeuro snapshots. Data are downloaded directly from the source,
verified by SHA-256, and stored outside this repository. Do not commit raw
data, participant identifiers, or research outputs.

```sh
python scripts/fetch.py ../rt-inputs
python src/analysis.py --data ../rt-inputs --out ../rt-results/summary.json
```

Sources (each release declares CC0; cite the original data creators):
- ADHD Dualcontrol Dataset, [ds005899 v1.0.2](https://openneuro.org/datasets/ds005899/versions/1.0.2).
- UCLA Consortium for Neuropsychiatric Phenomics LA5c,
  [ds000030 v1.0.0](https://openneuro.org/datasets/ds000030/versions/1.0.0),
  [data descriptor](https://doi.org/10.1038/sdata.2016.110).

Access and use remain subject to the source terms and applicable research
ethics and privacy requirements. The MIT license covers original software
only. No third-party data, unpublished manuscript, research results, or
private repository history are distributed here.

## Limitations

This statistic is a descriptive sequence measure, not a diagnosis.
Conditioning on marginal counts does not eliminate every source of
serial dependence. The score ignores errors and omissions as scored
events, and its individual reliability and clinical validity are not
established. Tests validate arithmetic and source-adapter behavior,
not clinical utility.

## License

[MIT](LICENSE), for the original software and its usage documentation.
AI-assisted coding and research development were used; scientific claims
require independent human review.
