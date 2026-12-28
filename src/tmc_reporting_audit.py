import json

import numpy as np
import pandas as pd

from tmc_sources import OUT


def checks_by_window(data):
    assert (data.one <= data.both).all() and (data.both <= data.all_reports).all()
    assert (data.filtered <= data.changes).all()
    for key in ['plan', 'pair', 'longest', 'predicted']:
        packets = data[key+'_initial'] + data[key+'_second']
        assert (packets <= data.one).all()
        assert data[key].eq(packets + data[key+'_flags']).all()
    assert data.cache_feedback.eq(data.cache_initial + data.cache_second + data.cache_flags).all()
    assert (data.cache_feedback <= data.filtered + data.cache_flags).all()
    split = data.predicted_reserved.eq(1)
    assert data.admit.eq(split & (data.bound > 1)).all()
    assert data.gated.eq(np.where(data.admit, data.predicted+1, data.one)).all()
    assert data.shared.eq(np.where(data.shared_split, data.pair, data.one)).all()
    assert data.override.eq(split & (data.bound > 1 + data.shared_saving)).all()
    assert data.adaptive.eq(np.where(data.override, data.predicted+1, data.shared)).all()
    for name, price in [('cache_select', 0), ('cache_paid', 1)]:
        assert data[name].eq(np.where(split & (data.cache_bound > price), data.cache_feedback+price, data.filtered)).all()
    assert data.worst.ge(data.protected).all()


def check_curve(raw, fixed):
    curve = pd.read_csv(OUT/'reporting_curve.csv')
    grid = sorted((set(raw.span) | set(raw.span/2)) - {0})
    assert curve.slot.tolist() == grid and len(grid) == 89
    eligible = raw.loc[raw.span >= 5]
    assert fixed.start.tolist() == eligible.start.tolist()
    assert fixed.two.eq(fixed.span >= 10).all()
    assert fixed.assigned.eq(fixed.predicted + fixed.predicted_reserved).all()
    assert fixed.repeat.eq(2*fixed.predicted).all() and fixed.robust_one.eq(2*fixed.one).all()
    for row in curve.itertuples():
        valid = raw.span >= row.slot
        two = raw.span >= 2*row.slot
        assert row.windows == valid.sum() and row.two == two.sum()
        for field in ['all_reports', 'one', 'gain', 'filtered']:
            assert getattr(row, field) == raw.loc[valid, field].sum()
        for field in ['predicted', 'assigned', 'adaptive', 'gated', 'shared', 'protected', 'worst', 'cache_select', 'cache_paid']:
            baseline = raw.filtered if field.startswith('cache') else raw.one
            if field in ('protected', 'worst'):
                baseline = 2*baseline
            count = raw.predicted + raw.predicted_reserved if field == 'assigned' else raw[field]
            assert getattr(row, field) == count[two].sum() + baseline[valid & ~two].sum()
        for field in ['predicted_flags','override','admit']:
            assert getattr(row, field) == raw.loc[two, field].sum()
    return len(grid)


def check_transfer(stem, table, expected):
    data = pd.read_csv(OUT/('reporting_'+stem+'.csv'))
    checks_by_window(data)
    assert not data.duplicated(['level','start']).any()
    assert set(data.level) == set(range(100))
    eligible = data.loc[data.span >= 5]
    assert len(eligible) == expected*100 and (eligible.span >= 10).all()
    assert data.isolated.eq(~data.duplicated(['level','epoch'],keep=False)).all()
    results = pd.read_csv(OUT/('reporting_'+table+'.csv')).set_index('level')
    assert len(results) == 400
    for subset, take in [('all', eligible.span > 0), ('small', eligible.sites <= 4),
                         ('larger', eligible.sites > 4), ('isolated', eligible.isolated)]:
        shown = results.loc[results.subset == subset].drop(columns='subset')
        groups = eligible.loc[take].groupby('level')
        actual = groups.sum(numeric_only=True)
        actual['windows'] = groups.size()
        actual['assigned'] = actual.predicted + actual.predicted_reserved
        actual['repeat'] = 2*actual.predicted
        pd.testing.assert_frame_equal(actual[shown.columns], shown)
        assert shown.adaptive.lt(shown.one).all()
    full = results.loc[results.subset == 'all']
    return {key: [float(value) for value in (1-full[key]/full.one).agg(['min','median','max'])]
            for key in ['predicted', 'assigned', 'gated', 'shared', 'adaptive']}


def verify_control(fixed):
    public = np.where(fixed.shared_split, fixed.pair_flags, 0)
    revised = fixed.override + np.where(fixed.override, fixed.predicted_flags, public)
    assert (public.sum(), revised.sum()) == (195, 241)
    assert (fixed.shared - public).sum() == 1854
    assert (fixed.adaptive - revised).sum() == 1512
    public_copies = np.where(fixed.shared_split, fixed.pair_fanout, fixed.one)
    revised_copies = np.where(fixed.override, fixed.predicted_fanout + fixed.sites, public_copies)
    assert (public_copies.sum(), revised_copies.sum()) == (3337,3891)
    sample = pd.read_csv(OUT/'unicast.csv')
    keys = ['period','start','epoch','span','one','gain']
    pd.testing.assert_frame_equal(sample[keys], fixed[keys])
    assert sample.selective.eq(sample.immediate+sample.requests+sample.replies).all()
    assert sample.robust.eq(sample.early+sample.polls+sample.answers).all()
    for gate, total in [('mode','flag'), ('safe','cautious'), ('stale','guarded')]:
        assert sample[total].eq(np.where(sample[gate], sample.all_polled, sample.one)).all()
        assert sample.loc[sample.span < 10, gate].eq(0).all()
    assert sample.stale.le(sample.safe).all() and sample.safe.le(sample['mode']).all()
    assert sample.safe.sum() == 444 and sample[sample.safe.eq(1)].one.sum() == 3360
    totals = pd.read_csv(OUT/'unicast_levels.csv')
    assert len(totals) == 200 and not totals.duplicated(['period','level']).any()
    for key, filename in [('mozi','reporting_levels'),('transfer','reporting_flying_levels')]:
        rows = pd.read_csv(OUT/(filename+'.csv')).query('subset == "all"')
        for field in ['level','one','gain']:
            np.testing.assert_array_equal(totals.loc[totals.period == key,field],rows[field])
    assert totals.cautious.lt(totals.one).sum() == 188 and totals.cautious.eq(totals.one).sum() == 9
    assert (totals.cautious-totals.one).max() == 6
    assert np.isclose((totals.cautious/totals.one-1).max(),6/675)
    counts = {'all_polled':2121,'selective':2313,'robust':3036,'flag':1779,'cautious':1760,'guarded':1757}
    for rule, count in counts.items():
        assert sample[rule].sum() == count
    return counts


def reporting_checks():
    raw = pd.read_csv(OUT/'reporting.csv')
    fixed = pd.read_csv(OUT/'reporting_deadline.csv')
    assert len(raw) == 638 and not raw.duplicated(['period','start']).any()
    assert raw.isolated.eq(~raw.duplicated(['period','epoch'],keep=False)).all()
    assert len(fixed) == 627 and fixed.two.sum() == 619
    checks_by_window(raw)
    checks_by_window(fixed)
    breaks = check_curve(raw, fixed)
    headline = dict(all_reports=6006, both=5927, one=3791, predicted=1590, predicted_initial=1151,
                    predicted_flags=79, predicted_second=360, assigned=2167, gated=2123, admit=487,
                    shared=2049, adaptive=1753, override=156, protected=2396, repeat=3180, worst=5014,
                    gain=8330, changes=816, filtered=623, cache_feedback=360, cache_select=352,
                    cache_paid=613, naive_gain=3785, naive_misses=51)
    for key, total in headline.items():
        assert fixed[key].sum() == total, key
    assert fixed.adaptive.where(fixed.span >= 15, fixed.shared).sum() == 1759
    increments = np.sort(fixed.worst - fixed.protected)[::-1]
    worst = fixed.protected.sum() + np.r_[0, np.cumsum(increments)]
    assert list(worst[56:59]) == [3169, 3180, 3191]
    assert fixed.loc[fixed.isolated, 'adaptive'].sum() == 1750
    assert fixed.loc[fixed.sites == fixed.all_reports, 'adaptive'].sum() == 579
    for item in pd.read_csv(OUT/'reporting_timed_intervals.csv').itertuples():
        case = fixed[fixed.period == item.period]
        assert (item.total, item.reference) == (case[item.tested].sum(), case[item.baseline].sum())
        assert np.isclose(item.relative, 1-item.total/item.reference)
        assert item.low7 <= item.high7 and item.low14 <= item.high14
    contact = pd.read_csv(OUT/'reporting_contact.csv')
    lower = contact.pivot(index=['period','start'], columns='mode', values='lower')
    intended = fixed[fixed.gain > 0].set_index(['period','start']).gain.sort_index()
    assert len(intended) == 85 and intended.equals(lower.snapshot)
    service = lower[['floor','ceil']].min(axis=1)
    assert (service.sum(), service.gt(0).sum(), service.eq(0).sum(), service.lt(0).sum()) == (3885, 68, 5, 12)
    prices = pd.read_csv(OUT/'reporting_switching.csv')
    roots = dict(mozi=1120/13, transfer=1990/7, pooled=179.25)
    for period, root in roots.items():
        part = prices[prices.period == period]
        gain = intended if period == 'pooled' else intended.loc[[period]]
        assert part.upper.tolist() == sorted(set(gain))
        assert part.lower.tolist() == [0] + part.upper.tolist()[:-1]
        assert np.allclose(part.zero.dropna(), [root]) and part.zero.count() == 1
        for interval in part.itertuples():
            chosen = gain[gain > interval.lower]
            values = service.loc[chosen.index]
            assert len(chosen) == interval.switches
            assert interval.service == (values-interval.lower).sum()
            assert interval.left_limit == (values-interval.upper).sum()
            assert interval.snapshot == (chosen-interval.lower).sum()
            assert (interval.service > 0) == (interval.lower < root)
            assert (interval.left_limit > 0) == (interval.upper < root)
    checks = json.loads((OUT/'reporting_checks.json').read_text())
    assert checks == dict(graphs=46, vectors=31680, protocols=500832, symbols=3228,
                          repair=dict(checks=2512159, transcripts=45830))
    return dict(totals=headline, unicast=verify_control(fixed), breakpoints=breaks, checks=checks, service=int(service.sum()),
                mozi=check_transfer('laser','levels',260), flying=check_transfer('flying','flying_levels',201))
