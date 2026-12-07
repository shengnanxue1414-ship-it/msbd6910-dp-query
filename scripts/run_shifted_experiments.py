"""Exact single-customer ShiftedInverse extension; original dual-root study unchanged."""
import csv,json,sqlite3,time,sys,hashlib,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.shifted_inverse import sum_profile,selection_profile,distribution,private_median
from src.mechanisms import sample_r2t,thresholds


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def run():
    cfg=json.loads((ROOT/'configs/shifted_inverse.json').read_text())
    out=ROOT/'results/shifted_inverse';out.mkdir(exist_ok=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    draws=[];summary=[];meta=[]
    for sf in cfg['scale_factors']:
        con=sqlite3.connect(f'file:{ROOT}/data/sf_{sf:g}/tpch.sqlite?mode=ro',uri=True)
        start=time.perf_counter();rows=con.execute((ROOT/'sql/q5_join.sql').read_text(),cfg['query']).fetchall();join_time=time.perf_counter()-start;con.close()
        owners=np.array([r[0] for r in rows]);raw=np.array([r[4] for r in rows],dtype=np.int64)
        # Public deterministic point clipping, independent of private maxima.
        values=np.minimum(raw,cfg['value_domain_units'])
        if sum(map(int,values))>cfg['sum_domain_units'] or len(values)>cfg['count_domain']:
            raise ValueError('Synthetic benchmark outside declared public total/count domain')
        start=time.perf_counter()
        profiles={'SUM':sum_profile(owners,values),'MAX':selection_profile(owners,values,1),
                  'MIN':selection_profile(owners,cfg['value_domain_units']-values,1)}
        profile_seconds=time.perf_counter()-start
        truth={'SUM':int(values.sum()),'MAX':int(values.max()) if len(values) else 0,
               'MIN':int(values.min()) if len(values) else cfg['value_domain_units'],
               'MEDIAN':int(np.sort(values)[::-1][(len(values)+1)//2-1]) if len(values) else 0}
        totals=-np.diff(profiles['SUM']).astype(float)/10000
        if totals.max(initial=0)>cfg['r2t_delta_dollars']:
            raise ValueError('Synthetic benchmark outside common per-customer domain')
        taus=thresholds(cfg['r2t_delta_dollars']);opts=np.array([np.minimum(totals,t).sum() for t in taus])
        info={'scale_factor':sf,'join_rows':len(values),'customers':len(np.unique(owners)),
              'point_clipped_rows':int((raw!=values).sum()),'true_answers_units':truth,
              'join_seconds':join_time,'profiles_seconds':profile_seconds,'settings':[]}
        np.savez(out/f'profiles_sf_{sf:g}.npz',**profiles)
        for eindex,eps in enumerate(cfg['epsilons']):
            streams=np.random.SeedSequence([cfg['seed'],int(sf*1000000),eindex]).spawn(5)
            for aindex,aggregate in enumerate(['SUM','MAX','MIN','MEDIAN']):
                start=time.perf_counter();rng=np.random.default_rng(streams[aindex]);n=cfg['repetitions']
                D=cfg['sum_domain_units'] if aggregate=='SUM' else cfg['value_domain_units']
                if aggregate=='MEDIAN':
                    output,private_counts=private_median(owners,values,D,cfg['count_domain'],eps,rng,n,cfg['beta'])
                else:
                    output=distribution(profiles[aggregate],D,eps,cfg['beta']).sample(rng,n)
                    if aggregate=='MIN':output=D-output
                seconds=time.perf_counter()-start
                add_results(draws,summary,sf,eps,aggregate,'ShiftedInverse',output,truth[aggregate],n,seconds)
                info['settings'].append({'epsilon':eps,'aggregate':aggregate,'profile_and_sampling_seconds':seconds})
            start=time.perf_counter()
            output=sample_r2t(opts,taus,eps,cfg['beta'],np.random.default_rng(streams[4]),cfg['repetitions'])*10000
            add_results(draws,summary,sf,eps,'SUM','R2T-Customer',output,truth['SUM'],cfg['repetitions'],time.perf_counter()-start)
            print(f'SF={sf:g} epsilon={eps:g} completed',flush=True)
        meta.append(info)
        save_csv(out/'draws.csv',draws);save_csv(out/'summary.csv',summary)
        (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    files=['src/shifted_inverse.py','scripts/run_shifted_experiments.py','configs/shifted_inverse.json','sql/q5_join.sql','tests/test_shifted_inverse.py']
    (out/'source_hashes.json').write_text(json.dumps({f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},indent=2))
    (out/'environment.json').write_text(json.dumps({'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},indent=2))
    plot(out,summary)


def add_results(draws,summary,sf,eps,agg,method,values,true,n,seconds):
    errors=np.abs(np.asarray(values,dtype=float)-true)/10000
    summary.append(dict(scale_factor=sf,epsilon=eps,aggregate=agg,mechanism=method,
      true_answer_dollars=true/10000,mean_absolute_error_dollars=float(errors.mean()),
      median_absolute_error_dollars=float(np.median(errors)),p10_absolute_error_dollars=float(np.quantile(errors,.1)),
      p90_absolute_error_dollars=float(np.quantile(errors,.9)),zero_fraction=float(np.mean(values==0)),
      repetitions=n,sampling_seconds=seconds))
    draws.extend(dict(scale_factor=sf,epsilon=eps,aggregate=agg,mechanism=method,repetition=i,
       output_units=int(v) if method=='ShiftedInverse' else float(v),absolute_error_dollars=float(errors[i])) for i,v in enumerate(values))


def plot(out,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for method in ['ShiftedInverse','R2T-Customer']:
        rr=[r for r in summary if r['scale_factor']==1 and r['aggregate']=='SUM' and r['mechanism']==method]
        for ax,key in zip(axes,['mean_absolute_error_dollars','median_absolute_error_dollars']):
            ax.plot([r['epsilon'] for r in rr],[r[key] for r in rr],'o-',label=method)
            ax.set(xscale='log',yscale='log',xlabel='Privacy budget epsilon',ylabel='Error (USD)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_title('SUM mean absolute error');axes[1].set_title('SUM median absolute error')
    fig.suptitle('Customer-only protection; SF=1; 200 repetitions per setting');fig.tight_layout();fig.savefig(out/'sum_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,agg in zip(axes,['MAX','MIN','MEDIAN']):
        for sf in [.01,.1,1]:
            rr=[r for r in summary if r['scale_factor']==sf and r['aggregate']==agg]
            ax.plot([r['epsilon'] for r in rr],[r['median_absolute_error_dollars'] for r in rr],'o-',label=f'SF={sf:g}')
        ax.set(xscale='log',yscale='log',title=agg,xlabel='Privacy budget epsilon',ylabel='Median absolute error (USD)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Exact ShiftedInverse, Customer-only protection');fig.tight_layout();fig.savefig(out/'selection_errors.png',dpi=180);plt.close(fig)

if __name__=='__main__':run()
