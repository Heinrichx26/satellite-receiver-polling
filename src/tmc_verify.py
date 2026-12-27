import hashlib
import json
import numpy as np
import pandas as pd
from tmc_benchmark_sources import BASE, DEST, MODELS
from tmc_sources import ARCHIVE, OUT


WINDOW = ['period', 'start']


KEY = WINDOW + ['seconds']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def match(reference, other, pairs, keys=KEY):
    joined = reference[keys + list(pairs)].merge(
        other[keys + list(pairs.values())], on=keys, how='outer', validate='one_to_one')
    assert not joined.isna().any().any()
    for source, target in pairs.items():
        assert joined[source].eq(joined[target]).all(), (source, target)


def policy_checks():
    cases = pd.read_csv(OUT/'policy_windows.csv')
    assert not cases.duplicated(KEY).any()
    assert len(cases) == 638 * 8 and cases.groupby(WINDOW).size().eq(8).all()
    assert cases.seconds.nunique() == 8 and cases.cost.ge(cases.floor).all()
    for prefix in ['', 'single_', 'two_', 'four_', 'uncapped_', 'immediate_', 'late_']:
        assert cases[prefix+'miss'].eq(0).all() and cases[prefix+'gain'].eq(cases.oracle).all()
    totals = cases.groupby('seconds').sum(numeric_only=True)
    published = pd.read_csv(OUT/'policy_summary.csv').set_index('seconds').sort_index()
    for column in ['eligible','single_cost','cost','floor','gain','rounds','loss','two_cost','two_rounds']:
        np.testing.assert_array_equal(totals[column],published[column])
    eligible = cases[cases.eligible == 1]
    sample = eligible[eligible.seconds == 5]
    assert len(eligible) == 4091 and len(sample) == 627
    covers = pd.read_csv(OUT/'covers.csv')
    match(eligible,covers,{'cost':'exact', 'rounds':'exact_rounds', 'early':'exact_early'})
    assert covers.exact.eq(covers.trimmed).all() and covers.exact_rounds.eq(covers.trimmed_rounds).all()
    flexible = pd.read_csv(OUT/'flexible.csv')
    match(eligible,flexible,{'plans0':'adaptive','plans0_single':'single'})
    assert flexible.minimum.le(flexible[['single','adaptive']].min(axis=1)).all()
    any_plan = flexible[flexible.seconds == 5]
    row = totals.loc[5]
    assert (row.single_cost,row.cost,row.floor,row.rounds,row.gain) == (3428,1248,1097,419,3800)
    assert (row.plans0_single,any_plan.minimum.sum(),row.plans0) == (3830,3782,3839)
    assert (row.switched,row.timeouts,row.survived,row.loss) == (42,180,18,500)
    assert sample.cost.eq(sample.floor).sum() == 579
    output = dict(windows=len(cases)//8, feasible_cases=len(eligible), eligible_at_5s=len(sample),
                  single=int(row.single_cost), adaptive=int(row.cost), lower_bound=int(row.floor),
                  saving=1-row.cost/row.single_cost, fraction_of_possible_saving_lower_bound=
                  (row.single_cost-row.cost)/(row.single_cost-row.floor),
                  snapshot_seconds=int(row.gain), worst_extra_loss_seconds=int(row.loss),
                  two_plan_saving=1-row.plans2/row.plans2_single,
                  all_plan_saving_upper_bound=1-any_plan.minimum.sum()/row.plans0_single,
                  matching_total_differences=int(covers.trimmed.ne(covers.exact).sum()),
                  matching_early_differences=int(covers.trimmed_early.ne(covers.exact_early).sum()))
    return sample, output


def contact_checks(sample):
    contacts = pd.read_csv(OUT/'contact.csv')
    assert contacts.lower.le(contacts.upper).all()
    lower = contacts.pivot(index=WINDOW,columns='mode',values='lower')
    match(sample[sample.gain>0],lower.reset_index(),{'gain':'snapshot'},WINDOW)
    assert lower.shape == (42,3) and not lower.isna().any().any()
    minima = lower[['floor','ceil']].min(axis=1)
    assert (lower.floor.sum(),lower.ceil.sum(),minima.sum(),minima.gt(0).sum()) == (3080,2220,1935,34)
    return dict(switches=len(lower), preceding=int(lower.floor.sum()), following=int(lower.ceil.sum()),
                minimum_by_window=int(minima.sum()), positive_both=int(minima.gt(0).sum()))


def test_checks(sample):
    tests = pd.read_csv(OUT/'testing.csv')
    totals = {}
    for (rule, variant), group in tests.groupby(['rule','variant']):
        match(sample, group.rename(columns={'gain':'verified'}),{'cost':'reference','floor':'lower','gain':'verified'})
        assert group.requests.ge(group.lower).all()
        totals[rule+'_'+variant] = int(group.requests.sum())
    assert totals == dict(split_one=3332,split_batch=2443,split_trim=1256,cut_one=2768,cut_batch=1428,cut_trim=1249)
    intervals = pd.read_csv(OUT/'test_intervals.csv').set_index(['rule','variant','period'])
    for index, group in tests.groupby(['rule','variant','period']):
        interval = intervals.loc[index]
        assert np.isclose(interval.relative,1-group.reference.sum()/group.requests.sum())
        assert interval.low7 <= interval.high7 and interval.low14 <= interval.high14
    comparison = pd.read_csv(OUT/'terminal_windows.csv').query('seconds == 5 and predictor == "forecast"')
    assert comparison.fixed_miss.eq(0).all()
    for rule, group in comparison.groupby('rule'):
        match(sample,group,{'gain':'fixed_gain'})
        totals[rule] = int(group.fixed.sum())
    return totals


def forecast_checks(sample, verify_sources=True):
    manifest = read_json(ARCHIVE/'tfb_files.json')
    assert manifest['origin'] == BASE and len(manifest['sha256']) == 29
    if verify_sources:
        for name, digest in manifest['sha256'].items():
            assert hashlib.sha256((DEST/name).read_bytes()).hexdigest() == digest, name
    forecasts = pd.read_csv(OUT/'forecasts'/'verification.csv')
    assert len(forecasts) == 10032 and forecasts.filter(regex='_miss$').eq(0).all().all()
    for label in ['decision_gain','winner_gain','single_gain']:
        assert forecasts[label].eq(forecasts.gain).all()
    runs = forecasts.groupby(['model','seed'])
    expected = {(name,seed) for name in MODELS for seed in (17,29,43)}
    assert set(runs.groups) == expected | {('transition',0)}
    assert runs.unreported.sum().eq(3029).all()
    assert runs.common_decision_gain.sum().eq(4050).all()
    for (model,seed), group in runs:
        assert sorted(group.set_index(WINDOW).index) == sorted(sample.set_index(WINDOW).index)
        if model in MODELS:
            record = read_json(OUT/'forecasts'/f'{model}_{seed}.json')
            assert (record['model'],record['seed']) == (model,seed)
            assert np.isfinite(record['validation']).all()
    neural = forecasts[forecasts.model != 'transition']
    totals = neural.groupby(['model','seed']).sum(numeric_only=True)
    saving = 1-totals.decision/totals.winner
    equal = neural.groupby(WINDOW).common_decision.nunique().eq(1).sum()
    assert equal == 621
    return dict(implementations=BASE, neural_runs=len(totals), evaluations=len(forecasts),
                common_plan_equal_counts=int(equal),saving_over_winner=[saving.min(),saving.max()])
