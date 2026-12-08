"""Chronological train/validation/test experiment. Never selects on test metrics."""
from pathlib import Path
import hashlib
import json
import numpy as np
from regression import load_rows, design, fit, predict, metrics, FEATURES

def run():
    rows = load_rows()
    assert len(rows) == 731 and len({r['dteday'] for r in rows}) == 731
    assert rows == sorted(rows, key=lambda r:r['dteday'])
    x = design(rows)
    y = np.asarray([float(r['cnt']) for r in rows])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    n1, n2 = int(len(rows)*.6), int(len(rows)*.8)
    candidates = []
    for alpha in [0, .001, .01, .1, 1]:
        model = fit(x[:n1], y[:n1], alpha)
        candidates.append(dict(alpha=alpha, **metrics(y[n1:n2], predict(model,x[n1:n2]))))
    selected = min(candidates, key=lambda v:v['rmse'])['alpha']
    # Freeze selection, then refit on all pre-test observations.
    model = fit(x[:n2], y[:n2], selected)
    pred = predict(model,x[n2:])
    month_means = {m:float(np.mean([float(r['cnt']) for r in rows[:n2] if int(r['mnth'])==m])) for m in range(1,13)}
    baseline_mean = np.full(len(rows)-n2,y[:n2].mean())
    baseline_season = np.asarray([month_means[int(r['mnth'])] for r in rows[n2:]])
    records = [dict(date=r['dteday'],actual=int(r['cnt']),predicted=float(p),error=float(p-float(r['cnt'])),row=r) for r,p in zip(rows[n2:],pred)]
    results = dict(samples=len(rows),features=FEATURES,feature_count=len(FEATURES),splits={name:dict(n=b-a,start=rows[a]['dteday'],end=rows[b-1]['dteday']) for name,a,b in [('train',0,n1),('validation',n1,n2),('test',n2,len(rows))]},candidates=candidates,selected_alpha=selected,model_test=metrics(y[n2:],pred),mean_baseline=metrics(y[n2:],baseline_mean),month_baseline=metrics(y[n2:],baseline_season),train_metrics=metrics(y[:n2],predict(model,x[:n2])),worst_cases=sorted(records,key=lambda r:abs(r['error']),reverse=True)[:5],predictions=records)
    source = dict(dataset='UCI Bike Sharing',url='https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',download='https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip',doi='10.24432/C5W894',sha256=hashlib.sha256(Path('day.csv').read_bytes()).hexdigest(),target='cnt',excluded=['casual','registered','atemp','instant','cnt'],note='Retrospective prediction conditional on observed daily weather; not a true day-ahead weather forecast.')
    model.update(features=FEATURES,provenance=source,fit_end=rows[n2-1]['dteday'],train_n=n2)
    for filename,data in [('model.json',model),('results.json',results)]:
        Path(filename).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    bundle=dict(model=model,results=results,rows=rows,repo='https://github.com/golilo11/bike-demand-regression')
    Path('model-data.js').write_text('const EXPERIMENT = '+json.dumps(bundle,ensure_ascii=False)+';\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in results.items() if k not in ['predictions','worst_cases']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    run()
