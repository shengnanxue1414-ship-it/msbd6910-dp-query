"""Verify extension files, exact SQL targets and all reported error summaries."""
import csv,json,sys,sqlite3,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.shifted_inverse import sum_profile,selection_profile,distribution
from src.mechanisms import sample_r2t,thresholds
p=ROOT/'results/shifted_inverse';cfg=json.loads((p/'config.json').read_text())
draws=list(csv.DictReader((p/'draws.csv').open()));summaries=list(csv.DictReader((p/'summary.csv').open()));metas=json.loads((p/'metadata.json').read_text())
assert len(summaries)==120 and len(draws)==24000
checks=[]
for meta in metas:
 sf=meta['scale_factor'];con=sqlite3.connect(f'file:{ROOT}/data/sf_{sf:g}/tpch.sqlite?mode=ro',uri=True)
 sql=(ROOT/'sql/q5_join.sql').read_text()
 # Independent SQL integer SUM/MIN/MAX and sorted ranks of point-clipped weights.
 D=cfg['value_domain_units']
 query=f'SELECT MIN(revenue_units,{D}) AS v, customer_id FROM ({sql}) ORDER BY v DESC'
 rows=con.execute(query,cfg['query']).fetchall();con.close()
 values=np.array([r[0] for r in rows],dtype=np.int64);owners=np.array([r[1] for r in rows])
 targets={'SUM':sum(map(int,values)),'MAX':int(values[0]),'MIN':int(values[-1]),'MEDIAN':int(values[(len(values)+1)//2-1])}
 assert targets==meta['true_answers_units']
 for s in [r for r in summaries if float(r['scale_factor'])==sf]:
  rr=[r for r in draws if float(r['scale_factor'])==sf and float(r['epsilon'])==float(s['epsilon']) and r['aggregate']==s['aggregate'] and r['mechanism']==s['mechanism']]
  assert len(rr)==cfg['repetitions']
  v=np.array([float(r['output_units']) for r in rr]);err=np.abs(v-targets[s['aggregate']])/10000
  np.testing.assert_allclose(err,[float(r['absolute_error_dollars']) for r in rr],atol=1e-7)
  for key,value in [('mean_absolute_error_dollars',err.mean()),('median_absolute_error_dollars',np.median(err)),('p10_absolute_error_dollars',np.quantile(err,.1)),('p90_absolute_error_dollars',np.quantile(err,.9)),('zero_fraction',np.mean(v==0))]:
   assert np.isclose(float(s[key]),value,atol=1e-7)
  assert float(s['true_answer_dollars'])==targets[s['aggregate']]/10000
  if s['mechanism']=='ShiftedInverse':
   limit=cfg['sum_domain_units'] if s['aggregate']=='SUM' else D
   assert np.all((v>=0)&(v<=limit))
 checks.append({'scale_factor':sf,'targets_units':targets,'summary_cells_verified':40,'raw_outputs_verified':8000})
(p/'audit.json').write_text(json.dumps({'checks':checks,'total_cells':120,'total_draws':24000,'passed':True},indent=2))
print('Passed: independent targets and all 120 cells / 24000 draws.')
