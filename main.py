"""Train and evaluate one prediction task from waveform windows. The task is the only required argument:

    python main.py --task medication     # is a drug group infused in this 60 s window?        (window-level)
    python main.py --task lab            # is lab X abnormal at this blood draw?                (lookback windows of the draw)
    python main.py --task icd            # does the admission have phenotype X (ICD-10 codes)?  (all windows of the stay)

    python main.py --task icd --set train.test_fold=all     # every fold, then the pooled evaluation
    python main.py --task icd --pool-only                   # pool folds already trained

Settings are in config/experiments/<task>.yaml (which extends base.yaml); --set section.key=value overrides one. All tasks
share the model (models/base_cnn.BagClassifier: early-fusion CNN, pooling over the bag, MLP head, one logit per target,
masked BCE) and the loop; they differ in the unit and bag sampling (dataset/dataset.py) and the metric:

    medication  within-subject AUROC per target (windows of one subject, on vs off, mean over subjects that have both),
                interval = subject bootstrap. Differences between subjects do not count, so no control is needed.
    lab, icd    AUROC per target over the observed units, interval = subject-level bootstrap, next to a
                demographics-only logistic regression (age group, ethnicity, gender) that the waveform model has to beat.

    python main.py --task medication --config config/experiments/neq_regression.yaml   # regress a rate (neq) instead of classifying

eval.metric: regression (medication only) turns the window-level task into regression: the target is log1p(rate / data.log_scale) of the
data.targets columns, the head output is used as is (no sigmoid), the loss is mse, and the metric is the within-subject
Spearman correlation between target and prediction (subjects whose target varies), next to pooled R2, MAE and correlation.

train.mode=multilabel trains one model across subjects with one sigmoid per target. The best epoch of a model is the one
with the highest mean validation metric over its targets. Subjects are split by the fold_<task> column of static.parquet
(fold f = test, f + 1 = validation, rest = training), so every subject is a test subject in exactly one fold and the pooled
evaluation scores every unit once, by a model that did not train on it.

train.mode=single (medication classification only) trains one model per patient for one target, against a time-only 1-NN:

    python main.py --task medication --config config/experiments/single_vasoactive.yaml
    python main.py --task medication --config config/experiments/single_norepinephrine.yaml

    Patients: those with usable windows both with and without the target. Their windows, in time order, are cut into
    single.n_blocks contiguous blocks (dataset.time_blocks, no validation block); each block is the test set once, with
    single.gap_windows windows on both sides left out of training. A fold is scored only if its training windows hold at
    least single.min_train windows of each class, and a patient is kept if the scored test windows hold at least
    single.min_eval of each class. Per fold, both models see the same windows:
        1-NN   the label of the training window nearest in time (clock time only)
        CNN    the model of this config trained from scratch on at most single.max_train evenly spaced training windows
               (neighbouring windows are near duplicates) for train.epochs epochs, one logit, BCE; the last epoch is used.
    Output, like the multi-subject folds: subject<id>/test_predictions.parquet per patient (every usable window in time order:
    fold (-1 = not scored), y_<target>, p_<target> of the CNN, p_1nn_<target>; a stopped run resumes at the next patient) and
    pooled.json: per patient the AUROC and AUPRC of both models over its out-of-fold windows, and over patients their means
    and CNN - 1-NN with patient bootstrap intervals (--pool-only rebuilds it from the predictions).
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset.dataset import (DEMOGRAPHIC_CATEGORIES, TASKS, BagDataset, BagSampler, WaveformWindowDataset, build_bag_datasets,
                             h5_validation, load_folds, make_units, time_blocks, window_time)
from ehr_utils import DRUG_GROUPS, DRUGS, LABS, PHENOTYPES, phenotypes_from_static
from models.base_cnn import BagClassifier, EarlyFusionEncoder


# ---- config ------------------------------------------------------------------------------------
def merge(base, over):
    """Recursive dict merge: the values of `over` replace those of `base`, nested dicts are merged key by key."""
    return {k: merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v for k, v in {**base, **over}.items()}


def load_config(path, overrides):
    """Experiment config at `path` with its `extends` chain resolved and the --set overrides applied.

    overrides: 'section.key=value' strings, the value parsed as YAML. Raises KeyError for a key that does not exist.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if 'extends' in cfg:
        cfg = merge(load_config(path.parent / cfg.pop('extends'), []), cfg)
    for item in overrides:
        key, value = item.split('=', 1)
        *parents, leaf = key.split('.')
        node = cfg
        for k in parents:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"--set {key}: no such config key")
        node[leaf] = yaml.safe_load(value)
    return cfg


# ---- training ----------------------------------------------------------------------------------
def get_device():
    """Apple MPS when available, else CPU."""
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def masked_bce_with_logits(logits, y, observed, pos_weight=None):
    """Binary cross-entropy over the observed (unit, target) entries only, averaged over them.
    logits, y: (B, T); observed: (B, T) bool, False for a target not measured for the unit (a lab not drawn), which adds nothing to the loss;
    pos_weight: optional (T,) weight of the positives of each target. 0 when nothing in the batch is observed."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction='none')
    observed = observed.to(loss.dtype)
    return (loss * observed).sum() / observed.sum().clamp(min=1)


def masked_regression_loss(pred, y, observed):
    """Mean squared error over the observed (unit, target) entries only; 0 when nothing in the batch is observed."""
    loss = (pred - y) ** 2
    observed = observed.to(loss.dtype)
    return (loss * observed).sum() / observed.sum().clamp(min=1)


def forward(model, batch, device, cols):
    """Move a batch to `device` and run the model -> (outputs, y, observed), the targets restricted to the columns `cols`."""
    b = {k: v.to(device) for k, v in batch.items()}
    return (model(b['x'], b['present'], b['mask']),
            b['y'][:, cols], b['observed'][:, cols])


def train_epoch(model, loader, optimizer, device, cols, pos_weight, max_batches=None, loss_fn=None):
    """One training pass over `loader` (at most max_batches batches), gradients clipped at norm 1 -> mean loss per unit.

    loss_fn: (outputs, y, observed) -> loss; None = masked BCE with pos_weight.
    """
    model.train()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        logits, y, observed = forward(model, batch, device, cols)
        loss = loss_fn(logits, y, observed) if loss_fn else masked_bce_with_logits(logits, y, observed, pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, device, cols, names, max_batches=None, regression=False):
    """-> DataFrame, one row per unit (its eval bags averaged): unit_id, subject_id, y_<n>, o_<n> (observed), p_<n>
    (probability, or the raw output for regression)."""
    model.eval()
    rows = []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        logits, y, observed = forward(model, batch, device, cols)
        d = {'unit_id': batch['unit_id'].numpy(), 'subject_id': batch['subject_id'].numpy()}
        for k, n in enumerate(names):
            d[f'y_{n}'], d[f'o_{n}'] = y[:, k].cpu().numpy(), observed[:, k].cpu().numpy().astype(float)
            d[f'p_{n}'] = (logits if regression else torch.sigmoid(logits))[:, k].cpu().numpy()
        rows.append(pd.DataFrame(d))
    pred = pd.concat(rows, ignore_index=True).groupby('unit_id', as_index=False).mean()
    return pred.astype({f'o_{n}': bool for n in names})


# ---- metrics -----------------------------------------------------------------------------------
def auroc(y, p):
    """Area under the ROC curve, or NaN when `y` holds only one class."""
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def auprc(y, p):
    """Average precision (area under the precision-recall curve); chance level is the prevalence of the positive class."""
    return average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan


def subject_auroc(pred, names):
    """One row per (subject, target) with windows of both classes: the subject's AUROC."""
    rows = [{'subject_id': s, 'target': n, 'auroc': auroc(g[f'y_{n}'], g[f'p_{n}'])} for n in names
            for s, g in pred[pred[[f'o_{n}']].to_numpy()[:, 0]].groupby('subject_id') if g[f'y_{n}'].nunique() == 2]
    return pd.DataFrame(rows, columns=['subject_id', 'target', 'auroc'])


def subject_spearman(pred, names):
    """One row per (subject, target) whose target and prediction both vary over the subject's windows: the Spearman correlation."""
    rows = []
    for n in names:
        for s, g in pred[pred[f'o_{n}']].groupby('subject_id'):
            y, p = g[f'y_{n}'].to_numpy(), g[f'p_{n}'].to_numpy()
            if np.ptp(y) > 0 and np.ptp(p) > 0:
                rows.append({'subject_id': s, 'target': n, 'spearman': spearmanr(y, p)[0]})
    return pd.DataFrame(rows, columns=['subject_id', 'target', 'spearman'])


def regression_pooled(pred, names, log_scale=None):
    """Per target, over all observed windows (subjects pooled, so differences between subjects count): R2, RMSE and MAE in the
    regression space, Pearson and Spearman correlation; with log_scale also the MAE of the rate itself (expm1(y) * log_scale, the
    prediction floored at 0)."""
    out = {}
    for n in names:
        o = pred[f'o_{n}'].to_numpy()
        y, p = pred[f'y_{n}'].to_numpy()[o], pred[f'p_{n}'].to_numpy()[o]
        d = {'n': int(o.sum()), 'r2': float(r2_score(y, p)), 'rmse': float(np.sqrt(np.mean((y - p) ** 2))), 'mae': float(mean_absolute_error(y, p)),
             'pearson': float(np.corrcoef(y, p)[0, 1]), 'spearman': float(spearmanr(y, p)[0])}
        if log_scale:
            d['mae_rate'] = float(mean_absolute_error(np.expm1(y) * log_scale, np.expm1(np.clip(p, 0, None)) * log_scale))
        out[n] = d
    return out


def resolve_targets(task, targets):
    """targets: a list of names, or 'all' = every lab (lab), phenotype (icd) or drug group (medication)."""
    if targets != 'all':
        return targets
    return {'lab': list(LABS.values()), 'icd': list(PHENOTYPES), 'medication': list(DRUG_GROUPS)}[task]


def score(pred, names, metric, min_per_class=0):
    """Per-target value used to choose the epoch: within-subject AUROC, or AUROC over the observed units.
    With min_per_class, a target with fewer observed positive or negative units than that is left out (NaN): its AUROC is too noisy."""
    if metric == 'within_subject':
        return subject_auroc(pred, names).groupby('target')['auroc'].mean().reindex(names)
    if metric == 'regression':
        return subject_spearman(pred, names).groupby('target')['spearman'].mean().reindex(names)
    per = pd.Series({n: auroc(pred.loc[pred[f'o_{n}'], f'y_{n}'], pred.loc[pred[f'o_{n}'], f'p_{n}']) for n in names})
    for n in names:
        obs = pred.loc[pred[f'o_{n}'], f'y_{n}']
        if min(obs.sum(), len(obs) - obs.sum()) < min_per_class:
            per[n] = np.nan
    return per


def interval(boots):
    """Percentile 95% interval of bootstrap values; NaN when there are 20 or fewer."""
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) > 20 else [np.nan, np.nan]


def summarize_within(sa, names, n_boot, seed, col='auroc'):
    """Per target, the mean over subjects of column `col` of `sa` (subject_auroc or subject_spearman output) with a
    subject bootstrap 95% interval, plus the macro mean over targets.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for n in names:
        a = sa.loc[sa['target'] == n, col].to_numpy()
        out[n] = ({'n': len(a), 'value': float(a.mean()), 'ci95': interval([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])}
                  if len(a) else {'n': 0, 'value': np.nan, 'ci95': [np.nan, np.nan]})
    out['macro'] = {'value': float(np.nanmean([v['value'] for v in out.values()])) if any(v['n'] for v in out.values()) else np.nan}
    return out


def summarize_pooled(pred, names, n_boot, seed, min_per_class=0):
    """AUROC over the observed units of each target, bootstrap over subjects (a subject's units move together).
    The macro leaves out targets with fewer than min_per_class observed positive or negative units (each is still reported)."""
    rng = np.random.default_rng(seed)
    groups = list(pred.groupby('subject_id').indices.values())
    arr = {n: (pred[f'y_{n}'].to_numpy(), pred[f'p_{n}'].to_numpy(), pred[f'o_{n}'].to_numpy()) for n in names}
    one = lambda n, idx, f=auroc: f(arr[n][0][idx[arr[n][2][idx]]], arr[n][1][idx[arr[n][2][idx]]])
    boots, boots_pr = {n: [] for n in names}, {n: [] for n in names}
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for n in names:
            a = one(n, idx)
            if not np.isnan(a):
                boots[n].append(a)
                boots_pr[n].append(one(n, idx, auprc))
    full = np.arange(len(pred))
    out = {n: {'n': int(arr[n][2].sum()), 'n_pos': int(arr[n][0][arr[n][2]].sum()), 'value': one(n, full), 'ci95': interval(boots[n]),
               'auprc': one(n, full, auprc), 'auprc_ci95': interval(boots_pr[n])} for n in names}
    for v in out.values():
        v['prevalence'] = v['n_pos'] / v['n'] if v['n'] else np.nan
    counted = [v for v in out.values() if min(v['n_pos'], v['n'] - v['n_pos']) >= min_per_class]
    out['macro'] = {'value': float(np.nanmean([v['value'] for v in counted])) if counted else np.nan,
                    'auprc': float(np.nanmean([v['auprc'] for v in counted])) if counted else np.nan,
                    'prevalence': float(np.nanmean([v['prevalence'] for v in counted])) if counted else np.nan, 'n_targets': len(counted)}
    return out


def demographic_baseline(train, test, names):
    """Test-unit probabilities from a logistic regression on one-hot age group, ethnicity and gender, per target."""
    sizes = [len(c) for c in DEMOGRAPHIC_CATEGORIES]
    onehot = lambda d: np.concatenate([np.eye(s)[d[:, i]] for i, s in enumerate(sizes)], axis=1)
    Xtr, Xte = onehot(train.u['demo']), onehot(test.u['demo'])
    d = {'unit_id': test.u['unit_id'], 'subject_id': test.u['subject_id']}
    for j, n in enumerate(names):
        o, y = train.u['observed'][:, j], train.u['y'][:, j]
        d[f'p_{n}'] = (LogisticRegression(C=1.0, max_iter=1000).fit(Xtr[o], y[o]).predict_proba(Xte)[:, 1] if len(np.unique(y[o])) == 2
                       else np.full(len(Xte), y[o].mean()))
        d[f'y_{n}'], d[f'o_{n}'] = test.u['y'][:, j], test.u['observed'][:, j]
    return pd.DataFrame(d).sort_values('unit_id').reset_index(drop=True)


def print_summary(summaries, title, metric):
    """Print each target's value and interval for every model in `summaries` (e.g. waveform and demographics), then the macro."""
    kind = {'within_subject': 'within-subject AUROC (subjects with both classes)',
            'regression': 'within-subject Spearman correlation (subjects whose target varies)'}.get(metric, 'AUROC over observed units')
    print(f"{title}: {kind}, mean [95% subject bootstrap]")
    names = [n for n in next(iter(summaries.values())) if n != 'macro']
    fmt = lambda v: f"{v['value']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" if v.get('n') else 'n/a'
    for n in names:
        first = next(iter(summaries.values()))[n]
        print(f"  {n:24s} " + ' | '.join(f"{k} {fmt(s[n])}" for k, s in summaries.items())
              + f" | n {first['n']}" + (f" ({first['n_pos']} pos)" if 'n_pos' in first else ''))
        if 'auprc' in first:
            print(f"  {'':24s} " + ' | '.join(f"{k} AUPRC {s[n]['auprc']:.3f} [{s[n]['auprc_ci95'][0]:.3f}, {s[n]['auprc_ci95'][1]:.3f}]" for k, s in summaries.items())
                  + f" | prevalence {first['prevalence']:.3f}")
    print(f"  {'macro':24s} " + ' | '.join(f"{k} {s['macro']['value']:.3f}" + (f" (AUPRC {s['macro']['auprc']:.3f})" if 'auprc' in s['macro'] else '')
                                          for k, s in summaries.items()))


def print_regression(pooled, title):
    """Print the regression_pooled metrics of every target."""
    print(f"{title}: pooled over all windows (subjects together)")
    for n, d in pooled.items():
        print(f"  {n:24s} R2 {d['r2']:.3f} | Pearson {d['pearson']:.3f} | Spearman {d['spearman']:.3f} | RMSE {d['rmse']:.4f} | MAE {d['mae']:.4f}"
              + (f" | MAE of the rate {d['mae_rate']:.4f}" if 'mae_rate' in d else '') + f" | n {d['n']}")


# ---- one fold ----------------------------------------------------------------------------------
def make_loader(dataset, cfg, train, seed):
    """DataLoader over a BagDataset: BagSampler indices when training, every bag in order otherwise."""
    t = cfg['train']
    kwargs = (dict(sampler=BagSampler(dataset.n_units, cfg['bag']['bags_per_epoch'], t['epoch_size'], seed), drop_last=True)
              if train else dict(shuffle=False))
    return DataLoader(dataset, batch_size=t['batch_size'], num_workers=t['workers'], persistent_workers=t['workers'] > 0, **kwargs)


def build_model(cfg, n_outputs, device):
    """BagClassifier with an EarlyFusionEncoder built from the config's model and data sections, seeded with train.seed."""
    m = cfg['model']
    torch.manual_seed(cfg['train']['seed'])
    encoder = EarlyFusionEncoder(channels=cfg['data']['channels'], drop_probs=m['drop_probs'], filters=tuple(m['filters']),
                                 fusion_dim=m['fusion_dim'])
    return BagClassifier(encoder, n_outputs, pooling=m['pooling'], hidden=m['hidden'], dropout=m['dropout']).to(device)


def positive_rate(train, cols):
    """Positive rate of each target over the observed training units; the mean target for regression."""
    obs = train.u['observed'][:, cols]
    return (train.u['y'][:, cols] * obs).sum(0) / np.clip(obs.sum(0), 1, None)


def train_model(cfg, device, train, val, test, cols, names, out, tag):
    """Train one model on the target columns `cols`; returns its test predictions."""
    t = cfg['train']
    model = build_model(cfg, len(cols), device)
    regression = cfg['eval']['metric'] == 'regression'
    pos = positive_rate(train, cols)
    pos_weight = (torch.tensor((1 - pos) / np.clip(pos, 1e-6, None), device=device, dtype=torch.float32)
                  if t['pos_weight'] and not regression else None)
    loss_fn = None
    if regression:      # start from the mean training target, the regression head is linear
        with torch.no_grad():
            model.head.mlp[-1].bias.copy_(torch.tensor(pos, dtype=torch.float32))
        loss_fn = lambda out, y, observed: masked_regression_loss(out, y, observed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t['epochs'])
    val_set = val
    if t['val_units'] and t['val_units'] < val.n_units:      # fixed random subset of the validation units
        units = np.sort(np.random.default_rng(t['seed']).choice(val.n_units, t['val_units'], replace=False))
        val_set = Subset(val, (units[:, None] * val.eval_bags + np.arange(val.eval_bags)).ravel())
    train_loader, val_loader, test_loader = (make_loader(d, cfg, d is train, t['seed']) for d in (train, val_set, test))
    history, best = [], -np.inf
    print(f"[{tag}] targets {names} | {sum(p.numel() for p in model.parameters()):,} parameters")
    for epoch in range(1, t['epochs'] + 1):
        start = time.time()
        loss = train_epoch(model, train_loader, optimizer, device, cols, pos_weight, t['max_batches'], loss_fn)
        scheduler.step()
        per = score(predict(model, val_loader, device, cols, names, t['max_batches'], regression), names, cfg['eval']['metric'], cfg['eval'].get('min_per_class', 0))
        value = float(per.mean()) if per.notna().any() else np.nan
        history.append({'epoch': epoch, 'train_loss': loss, 'val': per.to_dict(), 'val_macro': value})
        print(f"  epoch {epoch:2d} | loss {loss:.4f} | val {value:.4f} (" + ', '.join(f"{n} {v:.3f}" for n, v in per.items() if not np.isnan(v))
              + f") | {time.time() - start:.0f}s")
        value = -np.inf if np.isnan(value) else value
        if epoch == 1 or value > best:
            best = value
            torch.save(model.state_dict(), out / f'best_{tag}.pt')
    (out / f'history_{tag}.json').write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out / f'best_{tag}.pt', map_location=device, weights_only=True))
    return predict(model, test_loader, device, cols, names, t['max_batches'], regression)


def run_fold(cfg, task, windows, static, splits, aux, fold, root):
    """Train and test one fold under root/fold<k>.

    Writes config.json, best_joint.pt, history_joint.json, test_predictions.parquet and the files of the metric
    (subject_auroc / subject_spearman / test_predictions_demographics), then prints the fold's summary.
    """
    t, names = cfg['train'], cfg['data']['targets']
    out = root / f'fold{fold}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps({**cfg, 'train': {**t, 'test_fold': fold}}, indent=2))
    device = get_device()
    print(f"device {device}")
    train, val, test = build_bag_datasets(task, windows, static, splits, fold, names, aux, h5_root=cfg['data']['dir'],
                                          n_windows=cfg['bag']['n_windows'], eval_bags=cfg['bag']['eval_bags'], lab=cfg['data'].get('lab'),
                                          log_scale=cfg['data'].get('log_scale'),
                                          **{k: cfg['data'][k] for k in ('channels', 'max_nan_frac', 'std_min', 'plausible_range', 'cache_validity')})
    pos = (train.u['y'] * train.u['observed']).sum(0) / np.clip(train.u['observed'].sum(0), 1, None)
    print(f"  training {'mean target' if cfg['eval']['metric'] == 'regression' else 'positive rate'}: " + ', '.join(f"{n} {r:.3f}" for n, r in zip(names, pos)))
    pred = train_model(cfg, device, train, val, test, list(range(len(names))), names, out, 'joint')
    pred.to_parquet(out / 'test_predictions.parquet')
    metric = cfg['eval']['metric']
    if metric == 'regression':
        sa = subject_spearman(pred, names)
        sa.to_parquet(out / 'subject_spearman.parquet')
        reg = regression_pooled(pred, names, cfg['data'].get('log_scale'))
        (out / 'regression_pooled.json').write_text(json.dumps(reg, indent=2))
        print_summary({'waveform': summarize_within(sa, names, t['n_boot'], t['seed'], 'spearman')}, f"fold {fold} test", metric)
        print_regression(reg, f"fold {fold} test")
    elif metric == 'within_subject':
        sa = subject_auroc(pred, names)
        sa.to_parquet(out / 'subject_auroc.parquet')
        print_summary({'waveform': summarize_within(sa, names, t['n_boot'], t['seed'])}, f"fold {fold} test", metric)
    else:
        base = demographic_baseline(train, test, names)
        base.to_parquet(out / 'test_predictions_demographics.parquet')
        print_summary({'waveform': summarize_pooled(pred, names, t['n_boot'], t['seed'], cfg['eval'].get('min_per_class', 0)),
                       'demographics': summarize_pooled(base, names, t['n_boot'], t['seed'], cfg['eval'].get('min_per_class', 0))}, f"fold {fold} test", metric)


def pool_folds(root, cfg):
    """Pool the test predictions of every finished fold under `root` into pooled.json (plus regression_pooled.json for
    regression) and print the summary.
    """
    t, names, metric = cfg['train'], cfg['data']['targets'], cfg['eval']['metric']
    dirs = sorted(d for d in root.glob('fold*') if (d / 'test_predictions.parquet').exists())
    if not dirs:
        raise FileNotFoundError(f"no fold*/test_predictions.parquet under {root}")
    if metric == 'regression':
        sa = pd.concat([pd.read_parquet(d / 'subject_spearman.parquet') for d in dirs], ignore_index=True)
        summaries = {'waveform': summarize_within(sa, names, t['n_boot'], t['seed'], 'spearman')}
        reg = regression_pooled(pd.concat([pd.read_parquet(d / 'test_predictions.parquet') for d in dirs], ignore_index=True), names,
                                cfg['data'].get('log_scale'))
        (root / 'regression_pooled.json').write_text(json.dumps(reg, indent=2))
    elif metric == 'within_subject':
        sa = pd.concat([pd.read_parquet(d / 'subject_auroc.parquet') for d in dirs], ignore_index=True)
        summaries = {'waveform': summarize_within(sa, names, t['n_boot'], t['seed'])}
    else:
        summaries = {}
        for key, f in (('waveform', 'test_predictions.parquet'), ('demographics', 'test_predictions_demographics.parquet')):
            pooled = pd.concat([pd.read_parquet(d / f) for d in dirs], ignore_index=True)
            summaries[key] = summarize_pooled(pooled, names, t['n_boot'], t['seed'], cfg['eval'].get('min_per_class', 0))
    (root / 'pooled.json').write_text(json.dumps(summaries, indent=2))
    print_summary(summaries, f"pooled test over {len(dirs)} folds", metric)
    if metric == 'regression':
        print_regression(reg, f"pooled test over {len(dirs)} folds")


# ---- single mode: one model per patient --------------------------------------------------------
def nearest_in_time(t_train, y_train, t_test):
    """Time-only 1-NN: the label of the training window nearest in time to each test window (the earlier one on a tie)."""
    order = np.argsort(t_train, kind='stable')
    tt, yy = t_train[order], y_train[order]
    j = np.clip(np.searchsorted(tt, t_test), 1, len(tt) - 1)
    left = np.abs(t_test - tt[j - 1]) <= np.abs(tt[j] - t_test)
    return np.where(left, yy[j - 1], yy[j]).astype(float)


def patient_folds(own, static, y, s):
    """(train, test) row indices of the scored folds of one patient (`own`: its windows in time order, y: its labels)."""
    folds = []
    for k in range(s['n_blocks']):
        train, _, test = time_blocks(own, static, k, s['n_blocks'], s['gap_windows'], val=False)
        tr, te = np.flatnonzero(train), np.flatnonzero(test)
        if len(te) and min(y[tr].sum(), (~y[tr]).sum()) >= s['min_train']:
            folds.append((tr, te))
    return folds


def subset_units(u, idx):
    """The units of make_units output `u` at the indices `idx`."""
    return {k: [v[i] for i in idx] if k == 'rows' else v[idx] for k, v in u.items()}


def train_single(cfg, device, train, test, name):
    """Train a one-logit model on `train` for train.epochs epochs; the last epoch's test predictions (unit_id, p_<name>)."""
    t = cfg['train']
    model = build_model(cfg, 1, device)
    pos = positive_rate(train, [0])
    pos_weight = torch.tensor((1 - pos) / np.clip(pos, 1e-6, None), device=device, dtype=torch.float32) if t['pos_weight'] else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t['epochs'])
    loader = make_loader(train, cfg, True, t['seed'])
    for _ in range(t['epochs']):
        train_epoch(model, loader, optimizer, device, [0], pos_weight, t['max_batches'])
        scheduler.step()
    return predict(model, make_loader(test, cfg, False, t['seed']), device, [0], [name], t['max_batches'])


def run_single(cfg, windows, static, root):
    """train.mode single, see the module docstring: subject<id>/test_predictions.parquet, one patient at a time."""
    t, s, d, b = cfg['train'], cfg['single'], cfg['data'], cfg['bag']
    n = d['targets'][0]
    window_kwargs = {k: d[k] for k in ('channels', 'max_nan_frac', 'std_min', 'plausible_range', 'cache_validity')}
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(cfg, indent=2))
    keep, _ = h5_validation(static, d['dir'], d['channels'], d['max_nan_frac'], d['std_min'], cache=d['cache_validity'])(windows)
    w = windows[keep.to_numpy()].copy()
    w['time'] = window_time(w, static)
    w['subject_id'] = w['record_id'].map(static.drop_duplicates('record_id').set_index('record_id')['subject_id'])
    w = w.sort_values(['subject_id', 'time'], kind='stable')
    w['y'] = w[n].fillna(0).to_numpy() != 0

    # patients with windows of both classes; kept when the scored folds' test windows hold min_eval of each class
    mixed, kept = 0, []
    for sid, own in w.groupby('subject_id'):
        y = own['y'].to_numpy()
        if y.all() or not y.any():
            continue
        mixed += 1
        folds = patient_folds(own, static, y, s)
        if min(sum(int(y[te].sum()) for _, te in folds), sum(int((~y[te]).sum()) for _, te in folds)) >= s['min_eval']:
            kept.append((len(own), sid))
    kept = [sid for _, sid in sorted(kept)][:s['max_patients'] or None]          # smallest patients first
    print(f"{n}: {mixed} patients with and without it, {len(kept)} kept", flush=True)

    device = get_device()
    for sid in kept:
        out = root / f'subject{sid}' / 'test_predictions.parquet'
        if out.exists():                                                         # done in an earlier run
            continue
        own = w[w['subject_id'] == sid]
        y = own['y'].to_numpy()
        folds = patient_folds(own, static, y, s)
        base = WaveformWindowDataset(own, static, d['dir'], targets=[n], **window_kwargs)
        assert len(base) == len(own)
        units = make_units('medication', base, static, [n], None)
        hours = (own['time'] - own['time'].iloc[0]).dt.total_seconds().to_numpy() / 3600
        fold, p, p_1nn = np.full(len(own), -1), np.full(len(own), np.nan), np.full(len(own), np.nan)
        for k, (tr, te) in enumerate(folds):
            fold[te] = k
            p_1nn[te] = nearest_in_time(hours[tr], y[tr], hours[te])
            if len(tr) > s['max_train']:
                tr = tr[np.linspace(0, len(tr) - 1, s['max_train']).astype(int)]
            pred = train_single(cfg, device, BagDataset(base, subset_units(units, tr), b['n_windows'], b['eval_bags'], True),
                                BagDataset(base, subset_units(units, te), b['n_windows'], b['eval_bags'], False), n)
            p[pred['unit_id'].to_numpy()] = pred[f'p_{n}'].to_numpy()
        pred = pd.DataFrame({'unit_id': np.arange(len(own)), 'subject_id': sid, 'record_id': own['record_id'].to_numpy(),
                             'chunk_id': own['chunk_id'].to_numpy(), 'fold': fold, f'y_{n}': y.astype(np.float32),
                             f'p_{n}': p, f'p_1nn_{n}': p_1nn})
        out.parent.mkdir(exist_ok=True)
        pred.to_parquet(out)
        r = subject_result(pred, n)
        print(f"patient {sid} ({r['windows']} windows, {r['switches']} switches, {r['folds']} folds): "
              f"AUROC 1-NN {r['auroc_1nn']:.3f}, CNN {r['auroc_cnn']:.3f}", flush=True)


def subject_result(pred, n):
    """One patient's out-of-fold predictions (time order) -> its counts and the AUROC / AUPRC of the CNN and the 1-NN."""
    y, rec = pred[f'y_{n}'].to_numpy() == 1, pred['record_id'].to_numpy()
    scored = pred['fold'].to_numpy() >= 0
    r = {'subject_id': int(pred['subject_id'].iloc[0]), 'windows': len(pred), 'scored_windows': int(scored.sum()),
         'switches': int(((y[1:] != y[:-1]) & (rec[1:] == rec[:-1])).sum()), 'folds': int(pred.loc[scored, 'fold'].nunique()),
         'base_rate': float(y[scored].mean())}
    for m, col in (('cnn', f'p_{n}'), ('1nn', f'p_1nn_{n}')):
        v = pred[col].to_numpy()
        ok = scored & ~np.isnan(v)
        r[f'auroc_{m}'], r[f'auprc_{m}'] = float(auroc(y[ok], v[ok])), float(auprc(y[ok], v[ok]))
    return r


def pool_single(root, cfg):
    """pooled.json: per patient (subjects) and over patients the mean AUROC / AUPRC of the CNN and the 1-NN and of CNN - 1-NN,
    with patient bootstrap intervals."""
    t, n = cfg['train'], cfg['data']['targets'][0]
    files = sorted(root.glob('subject*/test_predictions.parquet'))
    if not files:
        raise FileNotFoundError(f"no subject*/test_predictions.parquet under {root}")
    res = pd.DataFrame([subject_result(pd.read_parquet(f), n) for f in files])
    rng = np.random.default_rng(t['seed'])

    def mean_ci(v):
        """Mean of the non-NaN values of `v` with a patient bootstrap 95% interval."""
        v = v[~np.isnan(v)]
        return {'value': float(v.mean()), 'ci95': interval([v[rng.integers(0, len(v), len(v))].mean() for _ in range(t['n_boot'])]), 'n': len(v)}

    pooled = {'target': n, 'patients': len(res), 'switches_median': float(res['switches'].median()), 'base_rate': float(res['base_rate'].mean())}
    for m in ('cnn', '1nn'):
        pooled[m] = {k: mean_ci(res[f'{k}_{m}'].to_numpy()) for k in ('auroc', 'auprc')}
    pooled['cnn_minus_1nn'] = {}
    for k in ('auroc', 'auprc'):
        diff = (res[f'{k}_cnn'] - res[f'{k}_1nn']).to_numpy()
        pooled['cnn_minus_1nn'][k] = {**mean_ci(diff), 'cnn_better': int((diff > 0).sum())}
    pooled['subjects'] = res.to_dict('records')
    (root / 'pooled.json').write_text(json.dumps(pooled, indent=2))

    fmt = lambda v, sign='': f"{v['value']:{sign}.3f} [{v['ci95'][0]:{sign}.3f}, {v['ci95'][1]:{sign}.3f}]"
    print(f"\n{n}: {pooled['patients']} patients, median {pooled['switches_median']:.0f} switches, base rate {pooled['base_rate']:.3f}; "
          f"mean over patients [95% patient bootstrap]")
    for k in ('auroc', 'auprc'):
        dk = pooled['cnn_minus_1nn'][k]
        print(f"  {k.upper():5s}  CNN {fmt(pooled['cnn'][k])} | 1-NN {fmt(pooled['1nn'][k])} | "
              f"CNN - 1-NN {fmt(dk, '+')} (CNN better in {dk['cnn_better']}/{dk['n']})")


def main():
    """Command-line entry point: parse the arguments, load the config and run the task (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=TASKS)
    p.add_argument('--config', default=None, help='default config/experiments/<task>.yaml')
    p.add_argument('--set', action='append', default=[], metavar='section.key=value', help='override a config value (repeatable)')
    p.add_argument('--pool-only', action='store_true', help="don't train, pool the folds (single: summarize the patients) already in the output folder")
    args = p.parse_args()
    cfg = load_config(args.config or f'config/experiments/{args.task}.yaml', args.set)
    cfg['data']['targets'] = resolve_targets(args.task, cfg['data']['targets'])
    t, names = cfg['train'], cfg['data']['targets']
    if cfg['eval']['metric'] == 'regression' and (args.task != 'medication' or any(n not in DRUG_GROUPS + ['neq'] + list(DRUGS) for n in names)):
        raise ValueError("eval.metric regression is for the medication task with rate columns of windows.parquet (e.g. neq)")
    if t['mode'] not in ('multilabel', 'single'):
        raise ValueError(f"train.mode must be multilabel or single, got {t['mode']!r}")
    root = Path((t['out'] or 'runs/{mode}/' + args.task).format(mode=t['mode']))     # {mode} = train.mode
    if t['mode'] == 'single':
        if args.task != 'medication' or cfg['eval']['metric'] == 'regression' or len(names) != 1:
            raise ValueError("train.mode single is for one window-level classification target (--task medication, no regression)")
        if not args.pool_only:
            data = Path(cfg['data']['dir'])
            run_single(cfg, pd.read_parquet(data / 'windows.parquet'), pd.read_parquet(data / 'static.parquet'), root)
        return pool_single(root, cfg)
    if not args.pool_only:
        data = Path(cfg['data']['dir'])
        windows, static = pd.read_parquet(data / 'windows.parquet'), pd.read_parquet(data / 'static.parquet')
        if cfg['data'].get('infused_only'):     # regression of the dose given an infusion: windows where a target is nonzero
            windows = windows[(windows[names] != 0).any(axis=1)]
        splits = load_folds(static, cfg['data'].get('fold_column') or f'fold_{args.task}')
        aux = None
        if args.task == 'lab':
            aux = pd.read_parquet(data / 'lab_events.parquet')     # one row per draw: hadm_id, draw_id, charttime, lab values
        elif args.task == 'icd':
            aux = phenotypes_from_static(static)[names].astype(np.float32)
        all_folds = t['test_fold'] == 'all'
        for fold in (range(int(splits.max()) + 1) if all_folds else [t['test_fold']]):
            print(f"\n=== {args.task}, test fold {fold} ({t['mode']}) ===")
            run_fold(cfg, args.task, windows, static, splits, aux, fold, root)
        if not all_folds:
            return
    pool_folds(root, cfg)


if __name__ == '__main__':
    main()
