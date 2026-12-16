"""Export full-recording predictions and evaluate with official SzCORE 2025 evaluator."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

# Each worker is a single CPU process; avoid nested BLAS/OpenMP pools.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
import pyedflib
from epilepsy2bids.annotations import Annotations
from szcore_evaluation.evaluate import evaluate_dataset
import shutil
from itertools import islice
from importlib.metadata import version


THRESHOLDS = {
    "catboost_authors": 0.44,
    "catboost_ours": 0.6299874663996922,
    "lookaroundnet_original": 0.85,
    "lookaroundnet_modified": 0.85,
}


def catboost_seconds(df, n):
    # Mean of all windows covering each second (offline reconstruction).
    a = df.start_sec.to_numpy(float)
    b = df.end_sec.to_numpy(float)
    p = df.probability.to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid CatBoost probabilities')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (b < a).any():
        raise ValueError('Invalid CatBoost window bounds')
    a = np.clip(np.ceil(a).astype(int), 0, n)
    b = np.clip(np.ceil(b).astype(int), 0, n)
    sums, counts = np.zeros(n+1), np.zeros(n+1)
    np.add.at(sums, a, p); np.add.at(sums, b, -p)
    np.add.at(counts, a, 1); np.add.at(counts, b, -1)
    sums, counts = sums.cumsum()[:-1], counts.cumsum()[:-1]
    return np.divide(sums, counts, out=np.full(n, np.nan), where=counts>0)


def lookaround_seconds(path, n):
    df = pd.read_csv(path)
    t = df.second.to_numpy(float)
    p = df.probability.to_numpy(float)
    if not np.isfinite(t).all() or not np.equal(t, np.floor(t)).all() or (t<0).any() or len(np.unique(t)) != len(t):
        raise ValueError(f'Invalid second indices: {path}')
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError(f'Invalid probabilities: {path}')
    t = t.astype(int)
    out = np.full(n, np.nan)
    # Complete 16-second blocks, stride 2 seconds, starting at zero.
    # The exporter fills unscored seconds with zero; do not score these.
    duration = int(t.max()) + 1 if len(t) else 0
    covered = 16 + 2 * ((duration - 16) // 2) if duration >= 16 else 0
    valid = (t < n) & (t < covered)
    out[t[valid]] = p[valid]
    return out


def export_hypothesis(path, hyp):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Official BIDS/SzCORE writer; includes a background row if no seizure.
    Annotations.loadMask(hyp, 1).saveTsv(str(path))


def prepare_recording(task):
    key, edf, cats, looks, root, bids, thresholds = task
    ref = edf.with_name(edf.name.replace('_eeg.edf', '_events.tsv'))
    if not ref.exists():
        return [dict(recording=key, status='missing_annotations')]
    df = pd.read_csv(ref, sep='\t')
    labels = df.eventType.astype(str).str.strip().str.lower()
    seizure = df.loc[labels.str.startswith('sz')]
    a = pd.to_numeric(seizure.onset, errors='coerce').to_numpy(float)
    d = pd.to_numeric(seizure.duration, errors='coerce').to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(d).all() or (d < 0).any() or (a < 0).any():
        return [dict(recording=key, status='invalid_annotations')]
    # Use exactly the same reference conversion as the official evaluator.
    y = Annotations.loadTsv(str(ref)).getMask(1)
    n = len(y)
    if n < 1:
        return [dict(recording=key, status='invalid_reference_duration')]
    with pyedflib.EdfReader(str(edf)) as reader:
        edf_duration = reader.file_duration
    # Do not silently change the official reference duration.
    if abs(edf_duration - n) >= 1:
        raise ValueError(f'Reference/EDF duration mismatch: {key}: {n} vs {edf_duration}')
    relative = ref.relative_to(bids)
    if not relative.parts[0].startswith('sub-'):
        raise ValueError(f'Expected BIDS subject directory: {relative}')
    target = root / 'reference' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref, target)
    probs = {k: catboost_seconds(v,n) for k,v in cats.items()}
    probs.update({k: lookaround_seconds(v,n) for k,v in looks.items()})
    rows = []
    for name in THRESHOLDS:
        p = probs.get(name, np.full(n, np.nan))
        valid = np.isfinite(p)
        idx = np.flatnonzero(valid)
        for width in (1,11):
            # All seconds are evaluated; uncovered seconds predict background.
            # Filter only actual model output, never across a missing-data gap.
            hyp = np.zeros(n, dtype=bool)
            if len(idx):
                for segment in np.split(idx, np.flatnonzero(np.diff(idx)>1)+1):
                    hyp[segment] = median_filter(p[segment], size=width, mode='nearest') >= thresholds[name]
            label = f'{name}_median{0 if width == 1 else width}'
            export_hypothesis(root / 'hypothesis' / label / relative, hyp)
        rows.append(dict(recording=key, model=name, status='scored',
                         reference_seconds=n, edf_seconds=edf_duration,
                         predicted_seconds=int(valid.sum()),
                         unpredicted_seconds=int((~valid).sum()),
                         reference_positive_seconds=int(np.count_nonzero(y)),
                         unpredicted_positive_seconds=int(np.count_nonzero(y[~valid]))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bids', type=Path, required=True)
    ap.add_argument('--predictions', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='Smoke test only')
    for name, default in THRESHOLDS.items():
        ap.add_argument('--threshold-' + name.replace('_','-'), type=float, default=default)
    args = ap.parse_args()
    if args.workers < 1 or args.limit < 0:
        ap.error('workers must be positive and limit nonnegative')
    thresholds = {name: getattr(args, 'threshold_' + name) for name in THRESHOLDS}
    if any(not 0 <= t <= 1 for t in thresholds.values()):
        ap.error('thresholds must be in [0,1]')
    if version('szcore-evaluation') != '0.0.7':
        raise RuntimeError('Install szcore-evaluation==0.0.7 for this evaluation')
    args.bids = args.bids.resolve()
    root = args.output.resolve()
    if root == args.bids or args.bids in root.parents:
        ap.error('output must be outside the BIDS directory')
    if root.exists() and any(root.iterdir()):
        ap.error('use an empty/new output directory to avoid stale annotations')
    root.mkdir(parents=True, exist_ok=True)
    import json
    (root/'configuration.json').write_text(json.dumps(dict(
        thresholds=thresholds, limit=args.limit,
        versions={p:version(p) for p in ('szcore-evaluation','timescoring','epilepsy2bids')},
        missing_predictions='background', median_seconds=[0,11]),indent=2))
    cats, looks = {}, {}
    for name in ('catboost_authors','catboost_ours'):
        df = pd.read_csv(args.predictions / f'{name}.csv')
        df['key'] = df.file_id.str.extract(r'(sub-[^_]+_ses-[^_]+_task-[^_]+_run-[^_]+)_eeg$', expand=False)
        if df.key.isna().any():
            raise ValueError(f'Unrecognized file_id in {name}')
        cats[name] = dict(tuple(df.groupby('key',sort=False)))
    for name in ('lookaroundnet_original','lookaroundnet_modified'):
        looks[name] = {p.name.removesuffix('_probs.csv'):p for p in (args.predictions/name).glob('*_probs.csv') if not p.name.startswith('._')}
    edfs = {}
    for p in args.bids.rglob('*_eeg.edf'):
        if p.name.startswith('._'):
            continue
        key = p.name.removesuffix('_eeg.edf')
        if key in edfs:
            raise ValueError(f'Duplicate EDF identifier: {key}')
        edfs[key] = p
    if not edfs:
        raise ValueError('No EDF files found')
    keys = sorted(edfs)
    if args.limit:
        keys = keys[:args.limit]
    def tasks():
        for key in keys:
            yield (key, edfs[key],
                   {k:v[key] for k,v in cats.items() if key in v},
                   {k:v[key] for k,v in looks.items() if key in v},
                   root, args.bids, thresholds)
    rows = []
    def collect(results):
        for i, result in enumerate(results,1):
            rows.extend(result)
            if i % 100 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} recordings prepared',flush=True)
    workers = min(args.workers,len(keys))
    if workers == 1:
        collect(map(prepare_recording,tasks()))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
            iterator = iter(tasks())
            def batches():
                while batch := list(islice(iterator, workers*8)):
                    yield from pool.map(prepare_recording,batch,chunksize=1)
            collect(batches())
    coverage = pd.DataFrame(rows)
    coverage.to_csv(root/'coverage.csv',index=False)
    excluded = coverage[coverage.status!='scored']
    excluded.to_csv(root/'excluded_recordings.csv',index=False)
    included = coverage[coverage.status=='scored']
    if included.empty:
        raise ValueError('No valid reference recordings')
    one = included[included.model==next(iter(THRESHOLDS))]
    print(f'Reference recordings: {len(one)}; hours: {one.reference_seconds.sum()/3600:.3f}; excluded: {len(excluded)}',flush=True)
    if not args.limit and one.reference_positive_seconds.sum()==0:
        raise ValueError('No reference seizure seconds')
    results = []
    for name in THRESHOLDS:
        for width in (0,11):
            label = f'{name}_median{width}'
            result = evaluate_dataset(root/'reference', root/'hypothesis'/label,
                                      root/f'{label}.json', avg_per_subject=True)
            row = dict(model=name, median_seconds=width,threshold=thresholds[name])
            for level in ('sample','event'):
                row.update({f'{level}_{metric}':value for metric,value in result[f'{level}_results'].items()})
            results.append(row)
    result = pd.DataFrame(results)
    result.to_csv(root/'szcore_results.csv',index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
