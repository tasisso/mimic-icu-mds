"""Datasets and samplers for waveform windows and bags of windows.

Reads the HDF5 recordings and parquet tables written by full_preprocessing.py:

    h5_validation, record_validity   which windows are usable in each channel (cached per recording)
    load_folds, fold_subjects        subject-level train / validation / test split of a fold_<task> column
    WaveformWindowDataset            one z-scored (C, T) window per item
    time_blocks, build_datasets      contiguous time blocks for the single-subject (one model per patient) mode
    make_units, BagDataset,          units (window, blood draw or admission) and the bags of windows the model
    BagSampler, build_bag_datasets   sees for each, for the medication, lab and icd tasks
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

# categories of the demographic fields of static.parquet
AGE_GROUPS = ('<46', '46-55', '56-65', '66-75', '76+')
ETHNICITY_GROUPS = ('WHITE', 'BLACK', 'HISPANIC/LATINO', 'ASIAN', 'OTHER', 'UNKNOWN')
GENDERS = ('M', 'F')
DEMOGRAPHIC_CATEGORIES = (AGE_GROUPS, ETHNICITY_GROUPS, GENDERS)


def encode_demographics(age_grouped, ethnicity_grouped, gender):
    """Label sequences (e.g. DataFrame columns) -> (N, 3) long tensor of category indices."""
    cols = []
    for values, cats in zip((age_grouped, ethnicity_grouped, gender), DEMOGRAPHIC_CATEGORIES):
        lookup = {c: i for i, c in enumerate(cats)}
        bad = sorted({str(v) for v in values if v not in lookup})
        if bad:
            raise ValueError(f"values not in {cats}: {bad}")
        cols.append(torch.tensor([lookup[v] for v in values], dtype=torch.long))
    return torch.stack(cols, dim=1)


def load_folds(static, column):
    """Series subject_id -> fold from a fold_<task> column of static.parquet (subjects the split does not cover are left out)."""
    if column not in static:
        raise ValueError(f"static has no column {column!r}; python full_preprocessing.py --folds-only writes fold_medication / fold_lab / fold_icd")
    return static.drop_duplicates('subject_id').set_index('subject_id')[column].dropna().astype(int).rename('fold')


def fold_subjects(splits, test_fold, n_folds=None):
    """(train, val, test) subject ids when `test_fold` is the test set; the next fold is validation."""
    n_folds = n_folds or int(splits['fold'].max()) + 1
    val_fold = (test_fold + 1) % n_folds
    f = splits['fold']
    return (splits.index[~f.isin([test_fold, val_fold])].to_numpy(),
            splits.index[f == val_fold].to_numpy(), splits.index[f == test_fold].to_numpy())


def record_validity(h5_path, max_nan_frac, std_min, channels, block=256):
    """(n_chunks, len(channels)) bool: window k of the recording is usable in the channel (at most max_nan_frac missing
    samples and the standard deviation of the others >= std_min[channel]). A channel missing from the file is never usable."""
    with h5py.File(h5_path, 'r') as f:
        size, n = int(f.attrs['fs']) * int(f.attrs['window_sec']), int(f.attrs['n_chunks'])
        out = np.zeros((n, len(channels)), bool)
        for c, ch in enumerate(channels):
            if ch not in f:
                continue
            for a in range(0, n, block):
                b = min(a + block, n)
                x = f[ch][a * size:b * size].reshape(b - a, size).astype(np.float64)
                nan = np.isnan(x)
                cnt = np.maximum(size - nan.sum(1), 1)
                x = np.where(nan, 0.0, x)
                mean = x.sum(1) / cnt
                std = np.sqrt((np.where(nan, 0.0, x - mean[:, None]) ** 2).sum(1) / cnt)
                out[a:b, c] = (nan.mean(1) <= max_nan_frac) & (nan.sum(1) < size) & (std >= std_min[ch])
    return out


def h5_validation(static, h5_root='data', channels=('PLETH', 'II', 'ABP'), max_nan_frac=0.1,
                  std_min={'PLETH': 1e-6, 'II': 1e-6, 'ABP': 3.0}, required=('PLETH', 'II'), cache=True):
    """Validation function(windows) -> (keep, present), computed from the waveforms instead of stored columns.

    present: bool DataFrame (one column per channel) of the channels usable in the window (see record_validity).
    keep: bool Series, True where every channel in `required` is present. An ABP channel that fails is masked, the window is kept.
    Reading all windows of a large dataset takes minutes, so with cache=True each recording's result is cached once as
    <h5_root>/_cache/window_validity/<recording>_<settings>.npy and reused (recomputed when the h5 file is newer; delete the
    folder to recompute). cache=False computes it every time and writes nothing.
    """
    root = Path(h5_root)
    s = static.drop_duplicates('record_id').set_index('record_id')
    channels = tuple(channels)
    tag = f"nan{max_nan_frac:g}_" + '_'.join(f"{ch}{std_min[ch]:g}" for ch in channels)

    def validity(h5_path):
        """(n_chunks, len(channels)) usable-window matrix of one recording, read from the cache when it is up to date."""
        file = root / h5_path
        cached = root / '_cache' / 'window_validity' / f"{Path(h5_path).stem}_{tag}.npy"
        if cache and cached.exists() and cached.stat().st_mtime >= file.stat().st_mtime:
            return np.load(cached)
        v = record_validity(file, max_nan_frac, std_min, channels)
        if cache:
            try:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.save(cached.with_suffix('.tmp.npy'), v)
                cached.with_suffix('.tmp.npy').replace(cached)
            except OSError:
                pass
        return v

    def validate(windows):
        """Rows of a windows.parquet frame -> (keep, present), see h5_validation."""
        record, chunk = windows['record_id'].to_numpy(), windows['chunk_id'].to_numpy()
        present = np.zeros((len(windows), len(channels)), bool)
        for rec, idx in pd.Series(np.arange(len(windows))).groupby(record).indices.items():
            v = validity(s.loc[rec, 'h5_path'])
            ok = chunk[idx] < len(v)
            present[idx[ok]] = v[chunk[idx][ok]]
        present = pd.DataFrame(present, index=windows.index, columns=list(channels))
        return present[list(required)].all(axis=1), present
    return validate


def standardize(x, channels, plausible_range):
    """(C, T) raw window -> z-scored window: samples outside plausible_range[channel] become NaN, then each channel is
    standardized by the mean and standard deviation of its own finite samples. Missing samples stay NaN (masked)."""
    x = x.astype(np.float64)
    for c, ch in enumerate(channels):
        if ch in plausible_range:
            lo, hi = plausible_range[ch]
            x[c, (x[c] < lo) | (x[c] > hi)] = np.nan
    valid = np.isfinite(x)
    n = np.maximum(valid.sum(1, keepdims=True), 1)
    mean = np.where(valid, x, 0.0).sum(1, keepdims=True) / n
    std = np.sqrt((np.where(valid, x - mean, 0.0) ** 2).sum(1, keepdims=True) / n)
    return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32)


class WaveformWindowDataset(Dataset):
    """Item: {'x': (C, T) float32, z-scored per channel, NaN where missing, 'present': (C,) bool,
    'y': (len(targets),) float32, 'subject_id': int64}.

    windows: windows.parquet rows to use (restricted to the subjects wanted); static: static.parquet.
    channels: the channels read, in order.
    validate: function(windows) -> (keep, present), default h5_validation(static, h5_root, channels, max_nan_frac, std_min);
        windows with keep False are dropped, and present (passed to the model as `present`) says which channels are usable.
    max_nan_frac, std_min: the window quality check of the default validation (see record_validity).
    cache_validity: the default validation reads and writes its per-recording cache (<h5_root>/_cache/window_validity);
        False = compute from the h5 files every time and write nothing.
    plausible_range: {channel: (lo, hi)}; samples outside become missing before z-scoring.
    targets: windows.parquet columns to predict; y is (len(targets),), 1 where the column is nonzero (multi-label). None = no
        targets (y has 0 columns), when only the windows are needed (e.g. the lab units of full_preprocessing.py).
    log_scale: with targets, y is instead the regression target log1p(column / log_scale).
    """

    def __init__(self, windows, static, h5_root='data', channels=('PLETH', 'II', 'ABP'), validate=None, max_nan_frac=0.1,
                 std_min={'PLETH': 1e-6, 'II': 1e-6, 'ABP': 3.0}, plausible_range={'ABP': (20.0, 280.0)}, targets=None,
                 log_scale=None, cache_validity=True):
        """Select the usable windows and precompute paths, targets and demographics (arguments: see the class docstring)."""
        if log_scale is not None and targets is None:
            raise ValueError("log_scale needs targets")
        keep, present = (validate or h5_validation(static, h5_root, channels, max_nan_frac, std_min, cache=cache_validity))(windows)
        windows, present = windows[keep], present.loc[keep]
        s = static.drop_duplicates('record_id').set_index('record_id')
        self.log_scale = log_scale
        self.channels = tuple(channels)
        self.plausible_range = plausible_range
        self.root = Path(h5_root)
        self.paths = windows['record_id'].map(s['h5_path']).to_numpy()
        self.chunk_id = windows['chunk_id'].to_numpy()
        self.subject_id = windows['record_id'].map(s['subject_id']).to_numpy()
        self.present = present[list(self.channels)].to_numpy()
        raw = windows[list(targets or [])].to_numpy(dtype=np.float64)   # (N, len(targets))
        self.y = (np.log1p(raw / log_scale) if log_scale else (raw != 0)).astype(np.float32)
        self.demo = encode_demographics(*(windows['record_id'].map(s[c]) for c in
                                          ('age_grouped', 'ethnicity_grouped', 'gender')))
        self._files = {}   # opened lazily, each DataLoader worker opens its own handles

    def __len__(self):
        """Number of usable windows."""
        return len(self.y)

    def _file(self, path):
        """Open the h5 file at `path` once per process -> (handle, samples per window)."""
        if path not in self._files:
            f = h5py.File(self.root / path, 'r')
            self._files[path] = (f, int(f.attrs['fs']) * int(f.attrs['window_sec']))
        return self._files[path]

    def __getitem__(self, i):
        """Window i as a dict of tensors (see the class docstring)."""
        f, size = self._file(self.paths[i])
        sl = slice(self.chunk_id[i] * size, (self.chunk_id[i] + 1) * size)
        x = standardize(np.stack([f[c][sl] if c in f else np.full(size, np.nan, np.float32) for c in self.channels]),
                        self.channels, self.plausible_range)
        return {'x': torch.from_numpy(x), 'present': torch.from_numpy(self.present[i]),
                'y': torch.tensor(self.y[i]), 'subject_id': torch.tensor(self.subject_id[i])}

    def __getstate__(self):
        """Pickle without the open h5 handles, so each DataLoader worker opens its own."""
        return {**self.__dict__, '_files': {}}   #h5py handles cannot be pickled to workers

    @property
    def pos_rate(self):
        """(len(targets),) fraction of positive windows per target (classification only)."""
        if self.log_scale:
            raise ValueError("pos_rate is only defined for classification (no log_scale)")
        return self.y.mean(0)

#For single subject sampling
def window_time(windows, static, window_sec=60):
    """Start time (datetime64) of each row of `windows`: the recording's start_time + chunk_id windows."""
    s = static.drop_duplicates('record_id').set_index('record_id')
    return (windows['record_id'].map(s['start_time']) + pd.to_timedelta(windows['chunk_id'] * window_sec, unit='s')).to_numpy()


def time_blocks(windows, static, test_fold, n_blocks=5, gap_windows=30, val=True):
    """(train, val, test) bool arrays over the rows of `windows` (single subject): its windows in time order are cut into n_blocks
    contiguous blocks of equal size; block test_fold is the test set, the next block (cyclically) validation, the rest
    training."""
    pos = np.empty(len(windows), int)
    pos[np.argsort(window_time(windows, static), kind='stable')] = np.arange(len(windows))   # rank of each row in time order
    block = pos * n_blocks // max(len(windows), 1)
    test = block == test_fold
    val = (block == (test_fold + 1) % n_blocks) if val else np.zeros(len(windows), bool)
    held = np.sort(pos[test | val])
    near = np.zeros(len(windows), bool)
    if len(held):
        j = np.clip(np.searchsorted(held, pos), 1, len(held)) - 1          # nearest held-out position at or below, and above
        k = np.clip(j + 1, 0, len(held) - 1)
        near = np.minimum(np.abs(pos - held[j]), np.abs(pos - held[k])) <= gap_windows
    return ~(test | val) & ~near, val, test


def build_datasets(windows, static, splits, test_fold, h5_root='data', subject='multi', subject_id=None, n_blocks=5,
                   gap_windows=30, **dataset_kwargs):
    """(train, val, test) WaveformWindowDatasets for one fold.

    subject: 'multi' = across subjects: splits (Series subject_id -> fold, load_folds) assigns whole subjects, fold test_fold
                 is the test set and the next fold validation (fold_subjects).
             'single' = one subject on its own (subject_id), for a model per patient: its windows are split in time into
                 n_blocks contiguous blocks with a gap of gap_windows (time_blocks); test_fold is the test block. splits is not used.
    Other arguments (validate, channels, max_nan_frac, std_min, plausible_range, targets, log_scale) go to the dataset.
    """
    s = static.drop_duplicates('record_id').set_index('record_id')
    subject_of = windows['record_id'].map(s['subject_id'])
    if subject == 'multi':
        masks = [subject_of.isin(subjects).to_numpy() for subjects in fold_subjects(splits.to_frame('fold'), test_fold)]
        return tuple(WaveformWindowDataset(windows[m], static, h5_root, **dataset_kwargs) for m in masks)
    if subject == 'single':
        if subject_id is None:
            raise ValueError("subject='single' needs subject_id")
        own = windows[(subject_of == subject_id).to_numpy()]
        if own.empty:
            raise ValueError(f"no windows for subject {subject_id}")
        return tuple(WaveformWindowDataset(own[m], static, h5_root, **dataset_kwargs)
                     for m in time_blocks(own, static, test_fold, n_blocks, gap_windows))
    raise ValueError(f"subject must be 'single' or 'multi', got {subject!r}")

#Multi subject unit sampling
'''
A unit is what gets one prediction; its bag is the windows the model sees for it. Only how units and bags are formed differs between the tasks:

    medication  unit = one window,                         bag = that window (n_windows = 1); target = the window's drug flags
    lab         unit = one blood draw (lab_events row),    bag = the admission's windows in the lookback before charttime (lookback/gap set in the lab config);
                                                           target = <lab>_abnormal, unobserved labs are masked
    icd         unit = one admission (hadm_id),            bag = all its windows across recordings; target = phenotype flags

A bag has n_windows windows: one from each of n_windows equal slices of the unit's time-ordered valid windows (a unit with
fewer windows contributes all of them, the rest is padding, mask = False). Training bags are random (BagSampler yields
(unit, seed) pairs, so they are reproducible whatever the number of DataLoader workers); evaluation bags are
deterministic, eval_bags per unit at fixed positions inside the slices, and their predictions are averaged.
Windows are read by WaveformWindowDataset, so validation, channels and demographics are the same for every task.'''

TASKS = ('medication', 'lab', 'icd')


def _groups(keys, order_by):
    """{key: base rows with that key, ordered by order_by}."""
    order = np.lexsort((order_by, keys))
    k = keys[order]
    cut = np.flatnonzero(np.diff(k)) + 1
    return {k[a]: order[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(order)])}


def make_units(task, base, static, names, aux, window_sec=60, lookback_windows=60, gap_windows=0, min_windows=1):
    """Units of a task from the windows of `base` (a WaveformWindowDataset).

    names: the target names. aux: lab_events DataFrame (lab), phenotype table indexed by hadm_id (icd), unused otherwise.
    lookback_windows, gap_windows, min_windows: lab only (data.lab of config/experiments/lab.yaml).
    Returns dict: rows (list of base row arrays, time-ordered), y (U, T) float32, observed (U, T) bool, subject_id (U,),
    demo (U, 3) long (for the demographics-only baseline) and unit_id (U,).
    """
    demo = base.demo.numpy()
    s = static.drop_duplicates('h5_path').set_index('h5_path')
    paths = pd.Series(base.paths)
    window_end = (paths.map(s['start_time']) + pd.to_timedelta((base.chunk_id + 1) * window_sec, unit='s')).to_numpy()
    if task == 'medication':
        n = len(base)
        return dict(rows=[np.array([i]) for i in range(n)], y=base.y.astype(np.float32), observed=np.ones(base.y.shape, bool),
                    subject_id=base.subject_id, demo=demo, unit_id=np.arange(n))
    rows, y, observed, uid = [], [], [], []
    if task == 'lab':
        # the admission's windows (across its recordings) ordered by the time they end; a draw's bag is the windows that
        # end in (draw - gap - lookback, draw - gap], all times counted in windows
        groups = _groups(paths.map(s['hadm_id']).to_numpy(), window_end)
        cols = [f'{n}_abnormal' for n in names]
        values = aux[cols].to_numpy(float)
        step = np.timedelta64(window_sec, 's')
        latest = aux['charttime'].to_numpy() - gap_windows * step
        for k, (hadm, hi) in enumerate(zip(aux['hadm_id'], latest)):
            g = groups.get(hadm)
            if g is None or np.isnan(values[k]).all():
                continue
            ends = window_end[g]
            sel = g[np.searchsorted(ends, hi - lookback_windows * step, 'right'):np.searchsorted(ends, hi, 'right')]
            if len(sel) >= max(min_windows, 1):
                rows.append(sel); y.append(np.nan_to_num(values[k])); observed.append(~np.isnan(values[k])); uid.append(aux['draw_id'].iloc[k])
    elif task == 'icd':
        time = (paths.map(s['start_time']) + pd.to_timedelta(base.chunk_id * window_sec, unit='s')).to_numpy()
        for hadm, g in _groups(paths.map(s['hadm_id']).to_numpy(), time).items():
            if hadm in aux.index:
                rows.append(g); y.append(aux.loc[hadm, names].to_numpy(np.float32)); observed.append(np.ones(len(names), bool)); uid.append(hadm)
    else:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    first = np.array([r[0] for r in rows])
    return dict(rows=rows, y=np.array(y, np.float32), observed=np.array(observed), subject_id=base.subject_id[first],
                demo=demo[first], unit_id=np.array(uid))


class BagDataset(Dataset):
    """Item: {'x': (K, C, T), 'present': (K, C) bool, 'mask': (K,) bool, 'y': (n_targets,) float32, 'observed': (n_targets,)
    bool, 'subject_id', 'unit_id'}; K = n_windows. train=True: indices are (unit, seed) pairs from
    BagSampler; train=False: index = unit * eval_bags + j."""

    def __init__(self, base, units, n_windows, eval_bags, train):
        """base: WaveformWindowDataset; units: output of make_units; n_windows: windows per bag;
        eval_bags: fixed bags per unit in evaluation; train: random bags indexed by BagSampler pairs when True.
        """
        self.base, self.u, self.n_windows, self.eval_bags, self.train = base, units, n_windows, eval_bags, train
        self.n_units = len(units['rows'])

    def __len__(self):
        """Number of units in training, units * eval_bags in evaluation."""
        return self.n_units * (1 if self.train else self.eval_bags)

    def positions(self, n, rng=None, q=0.5):
        """Positions among the unit's n time-ordered windows: one per slice, random (rng) or at fraction q of the slice."""
        if n <= self.n_windows:
            return np.arange(n)
        edges = np.linspace(0, n, self.n_windows + 1).astype(int)
        lo, hi = edges[:-1], edges[1:]
        return rng.integers(lo, hi) if rng is not None else lo + (q * (hi - lo)).astype(int)

    def __getitem__(self, item):
        """One bag: `item` is a (unit, seed) pair in training, or unit * eval_bags + j in evaluation."""
        if isinstance(item, tuple):
            unit, seed = item
            pos = self.positions(len(self.u['rows'][unit]), rng=np.random.default_rng(seed))
        else:
            unit, j = divmod(int(item), self.eval_bags)
            pos = self.positions(len(self.u['rows'][unit]), q=(j + 0.5) / self.eval_bags)
        items = [self.base[int(i)] for i in self.u['rows'][unit][pos]]
        x = torch.zeros(self.n_windows, *items[0]['x'].shape)
        present = torch.zeros(self.n_windows, items[0]['present'].shape[0], dtype=torch.bool)
        mask = torch.zeros(self.n_windows, dtype=torch.bool)
        x[:len(items)], present[:len(items)], mask[:len(items)] = torch.stack([it['x'] for it in items]), torch.stack([it['present'] for it in items]), True
        return {'x': x, 'present': present, 'mask': mask, 'y': torch.from_numpy(self.u['y'][unit]),
                'observed': torch.from_numpy(self.u['observed'][unit]),
                'subject_id': torch.tensor(self.u['subject_id'][unit]), 'unit_id': torch.tensor(self.u['unit_id'][unit])}


class BagSampler(Sampler):
    """Training indices: every unit equally often. Each epoch is epoch_size (unit, seed) pairs drawn from repeated shuffles
    of all units, or bags_per_epoch passes over all units when epoch_size is None."""

    def __init__(self, n_units, bags_per_epoch=1, epoch_size=None, seed=0):
        """n_units: units in the dataset; bags_per_epoch: passes per epoch when epoch_size is None;
        seed: base seed, combined with the epoch number so every epoch draws differently.
        """
        self.n_units, self.epoch_size, self.seed, self.epoch = n_units, epoch_size or n_units * bags_per_epoch, seed, 0

    def __len__(self):
        """Number of (unit, seed) pairs per epoch."""
        return self.epoch_size

    def __iter__(self):
        """Yield the (unit, seed) pairs of one epoch; each call advances the epoch counter."""
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        units = np.concatenate([rng.permutation(self.n_units) for _ in range(-(-self.epoch_size // self.n_units))])[:self.epoch_size]
        yield from zip(units.tolist(), rng.integers(0, 2 ** 32, len(units)).tolist())


def build_bag_datasets(task, windows, static, splits, test_fold, names, aux=None, h5_root='data', n_windows=16, eval_bags=4, lab=None,
                       log_scale=None, **window_kwargs):
    """(train, val, test) BagDatasets for one fold; splits: Series subject_id -> fold (fold_subjects convention).
    log_scale: medication only, regress log1p(rate / log_scale) of the target columns instead of classifying nonzero rates.
    lab: {lookback_windows, gap_windows, min_windows} for make_units (the config's data.lab), lab task only.
    window_kwargs: channels, max_nan_frac, std_min, plausible_range, cache_validity of WaveformWindowDataset."""
    subject = windows['record_id'].map(static.drop_duplicates('record_id').set_index('record_id')['subject_id'])
    sets = []
    for name, subjects, train in zip(('train', 'val', 'test'), fold_subjects(splits.to_frame('fold'), test_fold), (True, False, False)):
        base = WaveformWindowDataset(windows[subject.isin(subjects)], static, h5_root, **window_kwargs,
                                   targets=names if task == 'medication' else None, log_scale=log_scale if task == 'medication' else None)
        units = make_units(task, base, static, names, aux, **(lab or {}))
        print(f"  {name}: {len(units['rows']):,} units, {len(set(units['subject_id']))} subjects, "
              f"{sum(len(r) for r in units['rows']):,} windows")
        sets.append(BagDataset(base, units, n_windows, eval_bags, train))
    return tuple(sets)
