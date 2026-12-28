import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1]/'results'/'tmc'


def read(stem):
    return pd.read_csv(OUT/(stem+'.csv'))


def compare_rows(trace, other, keys):
    assert trace[keys].reset_index(drop=True).equals(other[keys].reset_index(drop=True)), keys


def validate_trace(stem, reference, keys):
    data = read(stem)
    old = read(reference)
    compare_rows(data, old, [*keys, 'start','span','epoch','sites','one'])
    assert not data.duplicated([*keys,'start']).any()
    actual = data.live & data.wins | ((data.known ^ data.live) & data.fails)
    assert actual.map(int.bit_count).equals(data.one)
    for key in ['bit','mask','direct']:
        assert (data[key+'_value'] <= data[key+'_group_value']+1e-8).all()
        split = (data[key+'_pos'] ^ data[key+'_neg']) & data.fails & data.wins
        assert (data[key+'_group_value']-data[key+'_value'] <= split.map(int.bit_count)+1e-8).all()
        assert split.map(int.bit_count).max() <= 2
        assert not ((data[key+'_group_pos'] ^ data[key+'_group_neg']) & data.wins & data.fails).any()
        initial = data[key+'_initial']
        selected = (data.live & data[key+'_pos']) | ((data.known ^ data.live) & data[key+'_neg'])
        assert selected.map(int.bit_count).equals(initial)
        final = data[key+'_final']
        requested = data[key+'_asked']
        assert (final <= requested).all() and (initial + final <= data.one).all()
        cost = initial + final + requested
        if key == 'bit':
            cost = np.where(requested>0,data.one+1,initial)
        if key == 'mask':
            cost = initial + final + requested.gt(0)
        assert (data[key] == cost).all()
        if key != 'direct':
            changed = data[key+'_change'].eq(1)
            assert (data[key+'_paid'] == np.where(changed,data[key]+1,data[key+'_public'])).all()
    assert (data.menu_select <= data.menu_one+1).all() and (data.menu_select_bit <= data.menu_one+1).all()
    return data


def deadline(data, limit, columns):
    eligible = data.loc[data.span>=limit].copy()
    single = eligible.span < 2*limit
    for key in columns:
        default = 'menu_one' if key.startswith(('menu','both','top')) else 'one'
        eligible.loc[single,key] = 0 if key.endswith('_change') else eligible.loc[single,default]
    return eligible


def split_checks():
    details = json.loads((OUT/'split_checks.json').read_text(encoding='utf-8'))
    assert details == dict(graphs=46,filters=55962,transcripts=621194,scores=106998,optima=4392,input_bounds=63360,
                           ternary_optima=4392,ternary_scores=106998)
    data = validate_trace('split','reporting',['period'])
    curve = read('split_curve')
    slots = np.unique(np.r_[data.span,data.span/2])
    assert np.array_equal(slots[slots>0],curve.slot)
    fields = curve.columns[2:].tolist()
    for row in curve.itertuples():
        eligible = deadline(data,row.slot,fields)
        assert len(eligible)==row.windows and np.array_equal(eligible[fields].sum(),row[3:])
    sample = deadline(data,5,fields)
    totals = {key:int(sample[key].sum()) for key in fields}
    assert (totals['bit'],totals['bit_group'],totals['one']) == (517,1330,3791)
    simple = deadline(data,5,['bit_yes'])
    assert simple.bit_yes.sum()==631
    shorter = sample.longer.ne(0)
    assert (shorter.sum(),sample.loc[shorter,'bit_group'].sum(),sample.loc[shorter,'bit'].sum()) == (324,817,460)
    for row in read('split_intervals').itertuples():
        part = sample.loc[sample.period == row.period]
        assert part[row.tested].sum()==row.total and part[row.baseline].sum()==row.reference
        assert abs(1-row.total/row.reference-row.relative)<1e-10
    service = read('split_service')
    compare_rows(service,sample,['start','period','plan','span','one','menu_one'])
    compare_rows(service,read('reporting_deadline'),['start','period','gain'])
    failed = sample.plan & sample.known & ~sample.live
    floor = np.where(sample.span < 10, sample.one, service.gain.gt(0)*(2+failed.gt(0).to_numpy()))
    assert np.array_equal(floor,service.floor) and sum(floor)==230
    backup = np.where(sample.span<10,service.backup_one,service.confirmed.gt(0)*(2+failed.gt(0).to_numpy()))
    assert np.array_equal(backup,service.backup_floor) and sum(backup)==1139
    assert (service.floor<=service.backup_floor).all() and (service.backup_floor<=service.menu_floor).all()
    assert service.menu_floor.sum()==3072 and (service.menu_floor<=sample.menu_select.to_numpy()).all()
    assert (service.backup_outcome==service.backup_floor).sum()==460
    assert (service.menu_floor==sample.menu_select.to_numpy()).sum()==368
    for key in ['bit','mask','direct','bit_group','mask_group','direct_group']:
        assert (sample[key]>=floor).all()
    for prefix in ['', 'backup_', 'fixed_']:
        base = prefix+'station'
        method = prefix+'outcome'
        assert (service[method+'_expected']<=service[base+'_expected']+1e-8).all()
        for name in [base,method]:
            assert (service[name]>=floor).all()
            if prefix != 'fixed_':
                assert (service[name] >= service.backup_floor).all()
    assert service.fixed_outcome.sum()==481 and service.backup_outcome.sum()==1521
    forecasts = read('split_forecasts')
    assert len(forecasts)==9405 and (forecasts.outcome_value<=forecasts.station_value+1e-8).all()
    assert set(forecasts.model)=={'amplifier','timekan','xpatch','duet','patchmlp'}
    assert set(forecasts.seed)=={17,29,43}
    for pair, runs in forecasts.groupby(['model','seed']):
        compare_rows(sample,runs,['start','period','one','plan'])
        assert runs.outcome.sum() < runs.station.sum()
    european = {}
    for orbit, reference in [('mozi','reporting_laser'),('transfer','reporting_flying')]:
        raw = validate_trace('split_'+orbit, reference, ['level'])
        counts = read('split_'+orbit+'_totals').set_index('level')
        assert counts.index.tolist()==list(range(100))
        observed = deadline(raw,5,fields).groupby('level')[fields].sum()
        assert counts.equals(observed)
        assert (counts.bit < counts.bit_group).all() and (counts.direct_either<counts.one).all()
        european[orbit] = dict(windows=len(raw),min_saving=float((1-counts.bit/counts.bit_group).min()))
    return dict(totals=totals,windows=len(sample),floor=int(sum(floor)),availability=int(service.fixed_outcome.sum()),
                backup=int(service.backup_outcome.sum()),backup_floor=int(sum(backup)),menu_floor=int(service.menu_floor.sum()),
                simple=int(simple.bit_yes.sum()),forecast_cases=len(forecasts),european=european,checks=details)


if __name__ == '__main__':
    print(split_checks())
