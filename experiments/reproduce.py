"""Offline, deterministic thesis audit and causal rerun. No InfluxDB required.

Run: python experiments/reproduce.py --self-test --output results/causal-v1
Historical full-series detectors remain retrospective tools. This runner uses
past-only model fitting and never backdates collective detection signals.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import unittest

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'program'))
from confiusionmatrix import calculate_metrics
from simulation.simulation import TradingSimulation1

ALGORITHMS = ('ZScore', 'IQR', 'LOF', 'DBSCAN')
KINDS = ('Point', 'Collective', 'Contextual')
COLUMNS = [f'{a}_{k}' for k in KINDS for a in ALGORITHMS]


@dataclass(frozen=True)
class Config:
    point_window: int = 7
    group_window: int = 7
    baseline_window: int = 49
    context_window: int = 50
    train_window: int = 49
    min_train: int = 20
    neighbours: int = 10
    contamination: float = 0.1
    eps: float = 0.2
    context_eps: float = 0.4
    min_samples: int = 15


def read_frame(path):
    frame = pd.read_csv(path, sep=None, engine='python', index_col='Date', parse_dates=True)
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError(f'Invalid dates in {path}')
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f'Dates must be unique and sorted in {path}')
    return frame


def binary(values):
    x = np.asarray(values)
    if x.ndim != 1 or not np.isin(x, [0, 1]).all():
        raise ValueError('Labels must be a complete one-dimensional binary array')
    return x.astype(int)


def session_data(frame):
    """Use XNYS dates as the US equity-session calendar; do not invent bars."""
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('Nonempty, sorted, unique price data required')
    prices = pd.to_numeric(frame['close'], errors='raise')
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('Closing prices must be finite and positive')
    sessions = xcals.get_calendar('XNYS').sessions_in_range(frame.index.min(), frame.index.max())
    out = frame.loc[frame.index.isin(sessions), ['close']].copy()
    missing = sessions.difference(out.index)
    if len(missing):
        raise ValueError(f'Missing expected trading sessions: {list(missing)}')
    out['Return'] = out['close'].pct_change(fill_method=None)
    return out


def detect_causal(frame, config=Config()):
    """NaN means not ready, never a normal observation. Signals are available at close.

    LOF novelty prediction is evaluated ONLY on a new observation, with scaling
    fitted to historical observations. DBSCAN's explicit inductive extension
    labels a new point anomalous iff it is outside eps of all historical cores.
    The latter is not sklearn DBSCAN.fit_predict on an augmented sample.
    """
    c = config
    if c.train_window < c.min_train or c.min_train <= max(c.neighbours, c.min_samples):
        raise ValueError('Training window/minimum incompatible with neighbours/min_samples')
    if min(c.point_window, c.group_window, c.baseline_window, c.context_window) < 2:
        raise ValueError('All windows must be at least two')
    r = frame['Return']
    sma = frame['close'].rolling(c.context_window).mean()
    slope = sma.diff().shift(1)
    deviation = frame['close'] - sma
    penalty = np.where(((slope > 0) & (deviation < 0)) |
                       ((slope <= 0) & (deviation > 0)), 1.2, 0.8)
    context = pd.DataFrame({'Return': r, 'Trend_Deviation': deviation * penalty})
    context.loc[slope.isna(), :] = np.nan
    group = r.rolling(c.group_window).sum()
    flags = pd.DataFrame(np.nan, index=frame.index, columns=COLUMNS)
    audit = []
    for kind in KINDS:
        value = group if kind == 'Collective' else r
        window = c.baseline_window if kind == 'Collective' else c.point_window
        history = value.shift(1).rolling(window)
        for algo in ('ZScore', 'IQR'):
            factor = 2.0 if algo == 'ZScore' else 1.5
            lower_factor = pd.Series(factor, index=frame.index)
            upper_factor = lower_factor.copy()
            if kind == 'Contextual':
                lower_factor *= np.where(slope > 0, 0.8, 1.2)
                upper_factor *= np.where(slope > 0, 1.2, 0.8)
            if algo == 'ZScore':
                centre, spread = history.mean(), history.std(ddof=1)
                lower, upper = centre - lower_factor * spread, centre + upper_factor * spread
            else:
                q1, q3 = history.quantile(.25), history.quantile(.75)
                lower, upper = q1 - lower_factor * (q3-q1), q3 + upper_factor * (q3-q1)
            ready = value.notna() & lower.notna() & upper.notna()
            if kind == 'Contextual':
                ready &= slope.notna()
            flags.loc[ready, f'{algo}_{kind}'] = ((value < lower) | (value > upper))[ready].astype(int)
        features = context if kind == 'Contextual' else value.to_frame('value')
        features = features.replace([np.inf, -np.inf], np.nan)
        for i in range(len(frame)):
            query = features.iloc[i:i+1]
            train = features.iloc[max(0, i-c.train_window):i].dropna()
            if query.isna().any().any() or len(train) < c.min_train:
                continue
            scaler = StandardScaler().fit(train)
            x_train, x_query = scaler.transform(train), scaler.transform(query)
            lof = LocalOutlierFactor(n_neighbors=c.neighbours,
                                    contamination=c.contamination, novelty=True).fit(x_train)
            flags.iloc[i, flags.columns.get_loc(f'LOF_{kind}')] = int(lof.predict(x_query)[0] == -1)
            eps = c.context_eps if kind == 'Contextual' else c.eps
            db = DBSCAN(eps=eps, min_samples=c.min_samples).fit(x_train)
            cores = db.components_
            noise = len(cores) == 0 or np.min(np.linalg.norm(cores-x_query[0], axis=1)) > eps
            flags.iloc[i, flags.columns.get_loc(f'DBSCAN_{kind}')] = int(noise)
            audit.append({'kind': kind, 'signal_date': str(frame.index[i].date()),
                          'train_start': str(train.index[0].date()),
                          'train_end': str(train.index[-1].date()), 'n_train': len(train)})
    return flags, pd.DataFrame(audit)


def backtest(frame, flags, allocation, fee_bps=10, slippage_bps=5,
             init_cash=10000., init_shares=100.):
    """Decide at close t, execute at close of next observed session t+1.

    The final unexecuted signal is dropped. Initial cash/shares are an existing
    endowment, as in the thesis. Mark-to-market ending wealth has no forced sale.
    """
    if not 0 < allocation <= 1 or min(fee_bps, slippage_bps, init_cash, init_shares) < 0:
        raise ValueError('Invalid portfolio/cost parameters')
    if not frame.index.equals(flags.index):
        raise ValueError('Signals must have exactly the same dates as prices')
    flags = binary(flags)
    price = frame['close'].to_numpy(dtype=float)
    if len(price) == 0 or not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError('Invalid prices')
    fee, slip = fee_bps / 10000., slippage_bps / 10000.
    cash, shares = init_cash, init_shares
    last_anomaly_price, pending = None, None
    wealth, trades = [], []
    for i, (date, close) in enumerate(zip(frame.index, price)):
        if pending is not None:
            side, signal_date = pending
            execution = close * (1 + slip if side == 'BUY' else 1 - slip)
            if side == 'BUY':
                budget = cash * allocation
                quantity = budget / (execution * (1 + fee))
                commission = quantity * execution * fee
                cash = max(0., cash - quantity * execution - commission)
                if cash < 1e-8:
                    cash = 0.
                shares += quantity
            else:
                quantity = shares * allocation
                commission = quantity * execution * fee
                cash += quantity * execution - commission
                shares = max(0., shares - quantity)
            if quantity * execution > 1e-8:
                trades.append({'signal_date': str(signal_date.date()), 'execution_date': str(date.date()),
                               'side': side, 'price': execution, 'quantity': quantity,
                               'fee': commission, 'cash_after': cash, 'shares_after': shares})
            pending = None
        if flags[i]:
            if last_anomaly_price is not None:
                if close < last_anomaly_price:
                    pending = ('BUY', date)
                elif close > last_anomaly_price:
                    pending = ('SELL', date)
            last_anomaly_price = close
        wealth.append(cash + shares * close)
    start = init_cash + init_shares * price[0]
    w = np.asarray(wealth)
    return {'roi_pct': (w[-1] / start - 1) * 100,
            'final_value': w[-1], 'trades_count': len(trades),
            'max_drawdown_pct': (1 - w / np.maximum.accumulate(np.r_[start, w])[1:]).max() * 100,
            'history': wealth, 'trades': trades}


def evaluate(flags, expert, protocol):
    if not flags.index.isin(expert.index).all():
        raise ValueError('Expert labels missing for evaluated dates')
    rows = []
    for kind in KINDS:
        truth = binary(expert.loc[flags.index, f'Expert_{kind}'])
        for algo in (*ALGORITHMS, 'AlwaysNormal', 'AlwaysAnomaly'):
            pred = (np.zeros(len(flags), dtype=int) if algo == 'AlwaysNormal' else
                    np.ones(len(flags), dtype=int) if algo == 'AlwaysAnomaly' else
                    binary(flags[f'{algo}_{kind}']))
            rows.append({'Protocol': protocol, 'Kind': kind, 'Algorithm': algo,
                         'N': len(truth), **calculate_metrics(truth, pred)})
    return pd.DataFrame(rows)


def legacy_audit(prices, labels, expert):
    if not prices.index.equals(labels.index) or not prices.index.equals(expert.index):
        raise ValueError('Original CSV dates differ; refusing silent intersection')
    metrics = evaluate(labels[COLUMNS], expert, 'Saved thesis labels')
    rows, logs = [], []
    for col in COLUMNS:
        if col.endswith('Collective'):
            continue
        result = TradingSimulation1().run(prices, binary(labels[col]))
        for allocation, values in result.items():
            rows.append({'Detector': col, 'Allocation': int(allocation[:-1]), 'ROI': values['roi_pct']})
            for date, side, price, quantity in values['trades']:
                logs.append({'Detector': col, 'Allocation': allocation, 'Date': str(date.date()),
                             'Side': side, 'Price': price, 'Quantity': quantity})
    return metrics, pd.DataFrame(rows), pd.DataFrame(logs)


def latex_table(frame, caption, label, decimals=4):
    def cell(value):
        text = f'{value:.{decimals}f}' if isinstance(value, (float, np.floating)) else str(value)
        return ''.join({'_':r'\_', '%':r'\%', '&':r'\&', '#':r'\#'}.get(ch,ch) for ch in text)
    lines = [r'\begin{longtable}{' + 'l'*len(frame.columns) + '}',
             r'\caption{' + caption + r'}\label{' + label + r'}\\', r'\toprule',
             ' & '.join(cell(v) for v in frame.columns) + r' \\', r'\midrule\endhead']
    lines.extend(' & '.join(cell(v) for v in row) + r' \\'
                 for row in frame.itertuples(index=False,name=None))
    return '\n'.join(lines + [r'\bottomrule\end{longtable}'])


def create_report(out, manifest, original, original_roi, corrected, roi, sensitivity):
    m = manifest
    parts = [r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.6cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{booktabs,longtable,graphicx,hyperref}
\title{Anomaly detection: reproducibility audit and causal rerun}
\author{Independent computational reanalysis}
\date{8 December 2026}
\begin{document}\maketitle
\section{Scope and provenance}
This report distinguishes recalculation from saved thesis labels from newly
generated past-only signals. The original source revision is
\texttt{bfffd73b43924f44207e1c92955c14caeaae05d7}.
Input file hashes, package versions, settings, per-date predictions, fitting
boundaries, portfolio paths and transaction logs accompany this report.
No live market data or InfluxDB export was downloaded. The supplied closing
prices have not been independently authenticated against a market vendor.
''', f"The supplied export contains {m['input_rows']} calendar-day rows, including "
        f"{m['weekend_rows']} weekend rows and {m['holiday_rows']} weekday market closures. "
        f"Filtering leaves {m['session_rows']} US equity-session dates. "
        f"The common post-warm-up evaluation has only {m['evaluation_rows']} sessions, "
        f"from {m['evaluation_start']} to {m['evaluation_end']}.\n",
        r'''\section{Corrected protocol}
Only observed closes on XNYS session dates are retained (a US equity closure
calendar proxy for Nasdaq-listed INTC). No interpolation or forward fill is
used. Returns are recomputed between successive retained sessions. Features
depend on data available through the current close. The context is a 50-session
SMA and its previous slope; context features retain the thesis penalty/reward
factors 1.2/0.8. Z-score (multiplier 2) and IQR (1.5) use the preceding seven
returns. Collective detection uses a seven-return sum and 49 preceding sums;
its signal is dated at detection, never backdated across the detected window.

LOF and DBSCAN fit each day on at most 49 prior feature vectors, requiring at
least 20. LOF uses ten neighbours, contamination 0.1 and novelty prediction
only for the new vector. Scaling is fitted solely to historical vectors.
DBSCAN uses min-samples 15 and eps 0.2 (point/collective) or 0.4 (contextual).
A new vector is flagged when farther than eps from every historical core;
with no cores it is flagged as anomalous. This inductive extension differs
from retrospective DBSCAN clustering and is explicitly part of the new method.

Unavailable warm-up predictions remain missing. All twelve detectors and the
two trivial classifiers are evaluated on the same dates. Existing expert
labels are retained on those dates; they were produced using the old charts
and need independent reannotation. These metrics measure agreement with those
labels, not validated anomaly-detection accuracy on new ground truth.

For point/context signals, the thesis price-comparison trading rule is kept,
but orders decided at close t execute at the next session close t+1. The first
anomaly establishes a reference. The last unexecuted order is dropped.
Allocations are 25/50/75/100 percent. Initial cash is 10000 and initial shares
100; these form an existing endowment. Ending positions are marked to market
without mandatory liquidation. Fee/slippage scenarios in basis points per
side are (0,0), (10,5), and (25,5); these are assumed sensitivity settings,
not estimates of actual broker costs. Fractional shares are allowed; no
interest, dividends or taxes are modelled. The passive comparator holds the
same initial endowment over exactly the same evaluation dates.

\section{Saved-label recalculation}
These are 12 recalculated metric rows and 32 ROI values, not a reconstruction
of unavailable pre-export history. The thesis contextual DBSCAN accuracy must
be 108/140 = 0.7714, rather than 0.8286. Contextual IQR predicts 39 anomalies,
not 29. IQR has contextual F1 0.5538 versus Z-score 0.5306. All saved-label
strategies have negative ROI. Point DBSCAN at 100 percent has ROI -26.11
percent and also exceeds the passive comparator (-26.55 percent).
''']
    for kind in KINDS:
        tab = original[(original.Kind == kind) & original.Algorithm.isin(ALGORITHMS)]
        parts.append(latex_table(tab[['Algorithm','TP','TN','FP','FN','Accuracy','F1_Score']],
                                 f'Saved-label audit: {kind}.', f'tab:old-{kind}'))
    parts.append(latex_table(original_roi.pivot(index='Detector', columns='Allocation', values='ROI').reset_index(),
                             'Saved-label ROI (percent), thesis simulation.', 'tab:old-roi', 2))
    parts.append(r'\section{New causal results}' + '\n')
    for kind in KINDS:
        tab = corrected[corrected.Kind == kind]
        parts.append(latex_table(tab[['Algorithm','N','TP','TN','FP','FN','Accuracy','F1_Score']],
                                 f'Past-only agreement with existing labels: {kind}.', f'tab:new-{kind}'))
    baseline = roi[roi.Detector == 'Passive'].iloc[0].ROI
    parts.append(f'The passive ROI on the common evaluation interval is {baseline:.4f} percent.\n')
    for fee, slip in ((0,0), (10,5), (25,5)):
        tab = roi[(roi.Fee_bps == fee) & (roi.Slippage_bps == slip) & (roi.Detector != 'Passive')]
        parts.append(latex_table(tab.pivot(index='Detector', columns='Allocation', values='ROI').reset_index(),
                                 f'Causal ROI (percent), fee {fee} bps and slippage {slip} bps per side.',
                                 f'tab:new-roi-{fee}', 2))
    parts.append(r'\section{Training-window sensitivity}' + '\n')
    parts.append('Only the density-model maximum training window changes (30, 49 or 70 sessions); '
                 'minimum training remains 20 and the evaluation dates are fixed. No parameter was selected '
                 'by the resulting expert-label agreement or trading return.\n')
    tab = sensitivity[sensitivity.Algorithm.isin(('LOF', 'DBSCAN'))]
    parts.append(latex_table(tab[['Train_window','Kind','Algorithm','N','TP','FP','FN','F1_Score']],
                             'Sensitivity on the identical evaluation dates.', 'tab:sensitivity'))
    best = roi[(roi.Fee_bps == 10) & (roi.Detector != 'Passive')].sort_values('ROI', ascending=False).iloc[0]
    best_name = best.Detector.replace('_', r'\_')
    parts.extend([r'\section{Interpretation and limitations}' + '\n',
        f"At the assumed 10 bps fee and 5 bps slippage, the largest observed ROI is "
        f"{best.ROI:.4f} percent ({best_name}, {int(best.Allocation)} percent allocation), "
        f"versus passive {baseline:.4f} percent. This is a descriptive maximum over multiple "
        "configurations, not a validated or preselected investment strategy.\n",
        r'''DBSCAN flags every evaluation session with these fixed parameters;
its classification results equal the always-anomaly baseline. Consequently,
its relatively higher trading ROI does not demonstrate useful anomaly
discrimination: the trading rule effectively receives a daily signal.

The corrected and original ROI tables have different data preparation,
available history and evaluation dates; their difference is not a controlled
estimate of the effect of one code fix. The short common interval, single
stock, single existing expert annotation, unverified vendor provenance and
absence of raw pre-period data prevent claims of universal method superiority,
statistical significance or live investment profitability. The causal rerun
is fully offline reproducible from the archived export, but does not restore
information missing from that export. Broader claims require original raw
session data including a longer pre-period, independent reannotation, more
stocks/time periods, and a prespecified chronological validation design.
\end{document}
'''])
    (out / 'report.tex').write_text('\n'.join(parts))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    files = ['intel_data.csv', 'intel_labeling_dataset.csv', 'intel_expert_labeling_dataset.csv']
    prices, labels, expert = [read_frame(ROOT / f) for f in files]
    old, old_roi, old_trades = legacy_audit(prices, labels, expert)
    prices_session = session_data(prices)
    config = Config()
    predictions, audit = detect_causal(prices_session, config)
    ready = predictions.notna().all(axis=1)
    dates = predictions.index[ready]
    if len(dates) < 2:
        raise ValueError('Insufficient common post-warm-up evaluation data')
    flags = predictions.loc[dates].astype(int)
    corrected = evaluate(flags, expert, 'Causal common interval')
    rows, trades, paths = [], [], []
    evaluation_prices = prices_session.loc[dates]
    for col in COLUMNS:
        if col.endswith('Collective'):
            continue
        for fee, slip in ((0,0), (10,5), (25,5)):
            for allocation in (.25,.5,.75,1.):
                res = backtest(evaluation_prices, flags[col], allocation, fee, slip)
                keys = {'Detector': col, 'Allocation': int(allocation*100),
                        'Fee_bps': fee, 'Slippage_bps': slip}
                rows.append({**keys, 'ROI': res['roi_pct'], 'Final_value': res['final_value'],
                             'Trades': res['trades_count'], 'Max_drawdown_pct': res['max_drawdown_pct']})
                trades.extend({**keys, **t} for t in res['trades'])
                paths.extend({**keys, 'Date': str(d.date()), 'Value': float(v)}
                             for d, v in zip(dates, res['history']))
    passive = backtest(evaluation_prices, pd.Series(0, index=dates), 1.)
    rows.append({'Detector':'Passive','Allocation':0,'Fee_bps':0,'Slippage_bps':0,
                 'ROI':passive['roi_pct'],'Final_value':passive['final_value'],
                 'Trades':0,'Max_drawdown_pct':passive['max_drawdown_pct']})
    paths.extend({'Detector':'Passive','Allocation':0,'Fee_bps':0,'Slippage_bps':0,
                  'Date':str(d.date()),'Value':float(v)} for d,v in zip(dates,passive['history']))
    sensitivity = []
    for window in (30,49,70):
        p, _ = detect_causal(prices_session, replace(config, train_window=window))
        result = evaluate(p.loc[dates], expert, f'Training window {window}')
        result['Train_window'] = window
        sensitivity.append(result)
    sensitivity = pd.concat(sensitivity, ignore_index=True)
    roi = pd.DataFrame(rows)
    manifest = {'source_revision':'bfffd73b43924f44207e1c92955c14caeaae05d7',
                'config':asdict(config), 'python':platform.python_version(),
                'versions':{n:importlib.metadata.version(n) for n in
                            ('numpy','pandas','scikit-learn','exchange-calendars','scipy','threadpoolctl')},
                'input_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
                'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'input_rows':len(prices),'weekend_rows':int((prices.index.dayofweek >= 5).sum()),
                'holiday_rows':int(((prices.index.dayofweek < 5) & ~prices.index.isin(prices_session.index)).sum()),
                'session_rows':len(prices_session),'evaluation_rows':len(dates),
                'evaluation_start':str(dates[0].date()),'evaluation_end':str(dates[-1].date()),
                'raw_vendor_data_verified':False,'randomness':'none; single numerical thread'}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    tables = {'original_metrics':old,'original_roi':old_roi,'original_trades':old_trades,
              'session_prices':prices_session,'causal_predictions':predictions,
              'training_audit':audit,'causal_metrics':corrected,'causal_roi':roi,
              'causal_trades':pd.DataFrame(trades),'portfolio_paths':pd.DataFrame(paths),
              'training_sensitivity':sensitivity}
    for name, table in tables.items():
        table.to_csv(output/f'{name}.csv', index=isinstance(table.index, pd.DatetimeIndex),
                     index_label='Date' if isinstance(table.index,pd.DatetimeIndex) else None,
                     float_format='%.12g')
    create_report(output, manifest, old, old_roi, corrected, roi, sensitivity)
    (output/'results.json').write_text(json.dumps({'manifest':manifest,
                'tables':{k:json.loads(v.reset_index().to_json(orient='records',date_format='iso'))
                          for k,v in tables.items()}},indent=2,allow_nan=False)+'\n')
    print(json.dumps(manifest,indent=2))
    print(roi.sort_values('ROI',ascending=False).head(6).to_string(index=False))


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = session_data(read_frame(ROOT/'intel_data.csv'))

    def test_calendar_and_returns(self):
        self.assertEqual(len(self.frame),97)
        self.assertFalse((self.frame.index.dayofweek >= 5).any())
        self.assertNotIn(pd.Timestamp('2026-07-03'),self.frame.index)
        self.assertAlmostEqual(self.frame.Return.iloc[1],117.05/127.86-1)

    def test_prefix_invariance_and_training_boundaries(self):
        full,audit = detect_causal(self.frame)
        for end in (60,80,90):
            partial,_ = detect_causal(self.frame.iloc[:end])
            pd.testing.assert_frame_equal(full.iloc[:end],partial)
        self.assertTrue((audit.train_end < audit.signal_date).all())
        self.assertTrue((audit.n_train >= Config().min_train).all())
        self.assertTrue(full.iloc[:20].isna().any(axis=1).all())

    def test_next_session_execution_and_no_borrowing(self):
        d=pd.date_range('2026-08-03',periods=4,freq='B')
        f=pd.DataFrame({'close':[100.,90.,80.,110.]},index=d)
        res=backtest(f,pd.Series([1,1,1,0],index=d),1.,10,5)
        self.assertEqual(res['trades'][0]['signal_date'],'2026-08-04')
        self.assertEqual(res['trades'][0]['execution_date'],'2026-08-05')
        self.assertEqual(res['trades'][0]['price'],80*1.0005)
        self.assertTrue(all(t['cash_after'] >= -1e-8 and t['shares_after'] >= -1e-8
                            for t in res['trades']))

    def test_last_signal_has_no_execution(self):
        f=self.frame.iloc[:3]
        res=backtest(f,pd.Series([1,0,1],index=f.index),1.)
        self.assertEqual(res['trades_count'],0)

    def test_invalid_labels_and_alignment_rejected(self):
        for x in ([0,np.nan],[0,2],[[0],[1]]):
            with self.assertRaises(ValueError): binary(x)
        with self.assertRaises(ValueError):
            backtest(self.frame.iloc[:2],pd.Series([0,1]),1.)
        with self.assertRaises(ValueError):
            calculate_metrics([0,1],[1])
        with self.assertRaises(ValueError):
            calculate_metrics([0,1],[0,np.nan])

    def test_constant_series_and_passive_portfolio(self):
        f=self.frame.copy()
        f['close']=100.
        f['Return']=0.
        flags,_=detect_causal(f)
        ready=flags.notna().all(axis=1)
        self.assertTrue((flags.loc[ready] == 0).all().all())
        result=backtest(f,pd.Series(0,index=f.index),1.)
        self.assertEqual(result['roi_pct'],0.)
        self.assertEqual(result['trades_count'],0)
        self.assertEqual(result['max_drawdown_pct'],0.)

    def test_known_metric_correction(self):
        t=[1]*11+[0]*97+[0]*17+[1]*15
        p=[1]*11+[0]*97+[1]*17+[0]*15
        self.assertAlmostEqual(calculate_metrics(t,p)['Accuracy'],108/140)

    def test_baseline_window_is_honoured(self):
        from rules.new_collective_anomaly_detector import newCollectiveAnomalyDetector
        self.assertEqual(newCollectiveAnomalyDetector(window_size=3,baseline_window=11).baseline_window,11)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'causal-v1')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.self_test:
            result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RegressionTests))
            if not result.wasSuccessful(): sys.exit(1)
        run(args.output)


if __name__ == '__main__':
    cli()
