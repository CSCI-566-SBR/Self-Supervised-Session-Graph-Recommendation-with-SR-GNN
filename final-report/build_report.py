"""Build the final research report from committed records; never trains models.

Run from the repository root:
    .venv/bin/python final-report/build_report.py
The source ref defaults to the audited final experiment commit. Requires the
project's existing NumPy/Matplotlib dependencies; no datasets/checkpoints.
"""
from __future__ import annotations
import argparse,base64,csv,hashlib,html,json,math,re,statistics as st,subprocess
from collections import defaultdict
from pathlib import Path
SOURCE_REF='6da0dc81166ecd145df55c0e3c91dc3b1f0fad3b'
POSTER_REF='1d96cd038a7f66f13dbdac407dfd549bc9c022eb'
MODELS=['SR-GNN','SR-GNN-DA','SASRec','Unmasked Recency','Masked Recency','Masked Uniform']
METRICS=['recall@10','mrr@10','ndcg@10','recall@20','mrr@20','ndcg@20']
CONDITIONS=['clean']+[f'{kind}_{rate:.2f}' for kind in ['deletion','mixed','substitution'] for rate in [.05,.10,.20]]
DATASETS=['diginetica','retailrocket']
LABELS={'diginetica':'Diginetica','retailrocket':'RetailRocket'}
REPO='https://github.com/CSCI-566-SBR/Self-Supervised-Session-Graph-Recommendation-with-SR-GNN'

def git(*args):return subprocess.check_output(['git',*args])
def load(ref,path):return json.loads(git('show',f'{ref}:{path}'))
def mean(values):return st.fmean(values)
def sample_std(values):return st.stdev(values) if len(values)>1 else None
def fmt(v,d=3):return '—' if v is None else f'{v:.{d}f}'
def pm(v):return f'{fmt(mean(v))} ± {fmt(st.stdev(v))}'
def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'
def csvwrite(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def classify(run,r):
 cfg=r['config'];p=r.get('model_params') or cfg.get('model_params',{});kind=r.get('model_type',cfg.get('model_type','srgnn'))
 if kind=='sasrec':return 'SASRec','primary'
 if kind!='srgnn_ssl':return ('SR-GNN-DA' if '_deletion_aug_' in run else 'SR-GNN'),'primary'
 mode=p.get('augmentation_mode','uniform_edge');budget=p.get('deletion_budget',.1);rnd=p.get('budget_rounding','nearest');mask=p.get('mask_identical_views',False)
 if mode=='recency_substitution':label='Masked Recency Substitution' if mask else 'Unmasked Recency Substitution'
 elif mode=='uniform_edge':label='Masked Uniform' if mask else 'Unmasked Uniform'
 else:label='Masked Recency' if mask else 'Unmasked Recency'
 primary=label in MODELS and budget==.2 and rnd=='nearest'
 return label, 'primary' if primary else 'supporting'
def read_records(ref):
 paths=git('ls-tree','-r','--name-only',ref,'experiments').decode().splitlines()
 canonical=[p for p in paths if re.fullmatch(r'experiments/[^/]+/results\.json',p)]
 records=[];long=[];files=[];history_rows=[];configurations=[];evaluation_hashes=defaultdict(set);disagreements=[]
 for path in sorted(canonical):
  raw=git('show',f'{ref}:{path}');r=json.loads(raw);run=path.split('/')[1];d=r['dataset'];seed=r['seed'];label,scope=classify(run,r)
  qpath=f'experiments/{run}/robustness_results.json';qraw=git('show',f'{ref}:{qpath}');q=json.loads(qraw)
  assert set(q)==set(CONDITIONS),(run,set(q))
  expected=60411 if d=='diginetica' else 58052
  assert all(q[c]['examples']==expected for c in CONDITIONS)
  for metric in METRICS:
   for c in CONDITIONS:assert math.isfinite(q[c][metric]) and 0<=q[c][metric]<=1
   gap=abs(r['test'][metric]-q['clean'][metric])
   if gap>1e-10:disagreements.append({'run':run,'metric':metric,'absolute_gap':gap})
   assert gap<1e-6,(run,metric,gap)
  cfg=r['config'];params=r.get('model_params') or cfg.get('model_params',{});hist=r['history'];first=hist[0].get('training_metrics',{})
  artifact=r.get('dataset_artifact',{});checks=r.get('dataset_checksums') or artifact.get('checksums',{})
  row={'run_id':run,'dataset':d,'model':label,'scope':scope,'seed':seed,'augmentation':params.get('augmentation_mode','none'),'budget':params.get('deletion_budget'),'rounding':params.get('budget_rounding','nearest') if params.get('augmentation_mode') else 'none','masked':params.get('mask_identical_views',False),'best_epoch':r['best_epoch'],'epochs_run':len(hist),'parameter_count':r['parameter_count'],'runtime_seconds':r['runtime_seconds'],'mean_epoch_seconds':mean([h['epoch_seconds'] for h in hist]),'clean_eval_seconds':q['clean'].get('eval_time_seconds'),'clean_eval_examples_per_second':q['clean']['examples']/q['clean']['eval_time_seconds'] if q['clean'].get('eval_time_seconds',0)>0 else None,'peak_gpu_memory_mib':r['peak_gpu_memory_bytes']/2**20 if r.get('peak_gpu_memory_bytes') is not None else None,'device':r.get('device'),'git_commit':r.get('git_commit'),'evaluation_git_commit':q['clean'].get('git_commit'),'checkpoint_sha256':q['clean'].get('checkpoint_sha256'),'checkpoint_file':q['clean'].get('checkpoint_file'),'checkpoint_metric':r.get('checkpoint_metric'),'data_protocol':artifact.get('protocol_version'),'python':r.get('software',{}).get('python'),'torch':r.get('software',{}).get('torch'),'numpy':r.get('software',{}).get('numpy'),'artifact_repository':artifact.get('repository',cfg.get('artifact_repository')),'artifact_revision':artifact.get('revision',cfg.get('artifact_revision')),'train_sha256':checks.get('train'),'validation_sha256':checks.get('validation'),'test_sha256':checks.get('test'),'mapping_sha256':checks.get('item_mapping'),'deterministic':cfg.get('deterministic'),'batch_size':cfg.get('batch_size'),'learning_rate':cfg.get('learning_rate'),'weight_decay':cfg.get('weight_decay'),'ssl_weight':params.get('ssl_weight'),'temperature':params.get('temperature'),'recency_gamma':params.get('recency_gamma'),'augmentation_seed':params.get('augmentation_seed'),'num_workers':cfg.get('num_workers'),'results_path':path,'robustness_path':qpath,'first_epoch_realized_edit_percent':100*first.get('realized_deletion_rate',first.get('realized_substitution_rate')) if first.get('realized_deletion_rate',first.get('realized_substitution_rate')) is not None else None,'first_epoch_zero_deletion_percent':first.get('zero_deletion_prefix_percentage'),'first_epoch_distinct_pair_percent':100*first['ssl_eligible_fraction'] if 'ssl_eligible_fraction' in first else None}
  for metric in METRICS:
   row['clean_'+metric]=100*q['clean'][metric]
   row['noisy_'+metric]=100*mean([q[c][metric] for c in CONDITIONS[1:]])
   row['drop_'+metric]=mean([100*(q['clean'][metric]-q[c][metric])/q['clean'][metric] for c in CONDITIONS[1:]])
  for c in CONDITIONS:
   checksum=q[c].get('test_checksum_sha256');assert checksum
   evaluation_hashes[d,c].add(checksum)
   long.append({'run_id':run,'dataset':d,'model':label,'scope':scope,'seed':seed,'condition':c,'examples':q[c]['examples'],'test_sha256':checksum,**{m:100*q[c][m] for m in METRICS},**{'relative_drop_'+m:100*(q['clean'][m]-q[c][m])/q['clean'][m] for m in METRICS},'eval_time_seconds':q[c].get('eval_time_seconds')})
  for epoch in hist:
   history_rows.append({'run_id':run,'dataset':d,'model':label,'scope':scope,'seed':seed,**{k:v for k,v in epoch.items() if not isinstance(v,dict)},**{'validation_'+k:v for k,v in epoch.get('validation',{}).items()},**{'training_'+k:v for k,v in epoch.get('training_metrics',{}).items()}})
  configurations.append({'run_id':run,'config':cfg,'model_params':params,'dataset_artifact':artifact,'software':r.get('software'),'recorded_training_commit':r.get('git_commit')})
  records.append(row)
  files.extend([{'path':path,'sha256':hashlib.sha256(raw).hexdigest()},{'path':qpath,'sha256':hashlib.sha256(qraw).hexdigest()}])
 assert len(records)==69 and sum(r['scope']=='primary' for r in records)==60
 assert sum(r['scope']=='supporting' for r in records)==9
 assert len(long)==690
 expected_support={(d,m,b,rnd) for d,m,b,rnd in [
  ('diginetica','Unmasked Uniform',.1,'nearest'),('diginetica','Unmasked Uniform',.1,'stochastic'),
  ('diginetica','Unmasked Uniform',.2,'nearest'),('diginetica','Unmasked Uniform',.2,'stochastic'),
  ('diginetica','Unmasked Recency',.1,'nearest'),('diginetica','Unmasked Recency',.1,'stochastic'),
  ('diginetica','Unmasked Recency',.2,'stochastic'),
  ('diginetica','Masked Recency Substitution',.2,'nearest'),('retailrocket','Masked Recency Substitution',.2,'nearest')]}
 assert {(r['dataset'],r['model'],r['budget'],r['rounding']) for r in records if r['scope']=='supporting'}==expected_support
 assert all(r['seed']==2028 for r in records if r['scope']=='supporting')
 for row in long:
  for cutoff in [10,20]:
   assert row[f'mrr@{cutoff}']<=row[f'ndcg@{cutoff}']+1e-9<=row[f'recall@{cutoff}']+2e-9
  for name in ['recall','mrr','ndcg']:assert row[f'{name}@10']<=row[f'{name}@20']+1e-9
 assert all(len(h)==1 for h in evaluation_hashes.values())
 for d in DATASETS:
  for model in MODELS:assert sorted(r['seed'] for r in records if r['dataset']==d and r['model']==model and r['scope']=='primary')==list(range(2024,2029))
  primary=[r for r in records if r['scope']=='primary' and r['dataset']==d]
  for k in ['validation_sha256','test_sha256','mapping_sha256']:assert len({r[k] for r in primary})==1
  assert len({r['train_sha256'] for r in primary if r['model']!='SR-GNN-DA'})==1
  for r in primary:
   if r['model']=='SR-GNN-DA':assert r['train_sha256']!=next(v['train_sha256'] for v in primary if v['model']=='SR-GNN')
 archives=[]
 for name in ['results_cpu.json','results_gpu.json']:
  path='experiments/srgnn_diginetica_global_recursive_seed2028/'+name;r=load(ref,path)
  archives.append({'file':path,'device':r.get('device'),'seed':r.get('seed'),'clean_recall@20':100*r['test']['recall@20'],'clean_mrr@20':100*r['test']['mrr@20'],'runtime_seconds':r['runtime_seconds'],'git_commit':r.get('git_commit'),'note':'Historical verification; not an independent seed in the repeated comparison.'})
 return records,long,history_rows,configurations,{'source_ref':ref,'canonical_runs':69,'primary_runs':60,'supporting_runs':9,'evaluation_rows':690,'historical_records':archives,'shared_evaluation_hashes':{f'{d}/{c}':next(iter(h)) for (d,c),h in evaluation_hashes.items()},'result_clean_roundoff_differences':disagreements,'record_files':files}
def summarize(records,long):
 groups=defaultdict(list)
 for r in records:
  if r['scope']=='primary':groups[r['dataset'],r['model']].append(r)
 summary=[];deltas=[]
 for d in DATASETS:
  for model in MODELS:
   rows=groups[d,model];b={r['seed']:r for r in groups[d,'SR-GNN']}
   row={'dataset':d,'model':model,'seeds':5}
   for split in ['clean','noisy','drop']:
    for metric in METRICS:
     key=split+'_'+metric;values=[r[key] for r in rows];row[key+'_mean']=mean(values);row[key+'_sample_std']=st.stdev(values)
     if split!='drop':
      ds=[r[key]-b[r['seed']][key] for r in rows]
      deltas.append({'dataset':d,'model':model,'reference':'SR-GNN','metric':key,'mean_delta_pp':mean(ds),'sample_std_delta_pp':st.stdev(ds),'positive_seeds':sum(x>1e-12 for x in ds),'negative_seeds':sum(x < -1e-12 for x in ds),'ties':sum(abs(x)<=1e-12 for x in ds)})
   for key in ['mean_epoch_seconds','runtime_seconds','peak_gpu_memory_mib']:
    vals=[r[key] for r in rows if r[key] is not None];row[key+'_mean']=mean(vals) if vals else None;row[key+'_sample_std']=sample_std(vals)
   row['parameter_count']=rows[0]['parameter_count'];assert len({r['parameter_count'] for r in rows})==1
   summary.append(row)
 # Additional paired comparisons are explicit, not mixed with backbone deltas.
 for d in DATASETS:
  for a,bmodel in [('Masked Recency','Unmasked Recency'),('Masked Recency','Masked Uniform')]:
   b={r['seed']:r for r in groups[d,bmodel]}
   for key in ['clean_recall@20','clean_mrr@20','noisy_recall@20','noisy_mrr@20']:
    ds=[r[key]-b[r['seed']][key] for r in groups[d,a]]
    deltas.append({'dataset':d,'model':a,'reference':bmodel,'metric':key,'mean_delta_pp':mean(ds),'sample_std_delta_pp':st.stdev(ds),'positive_seeds':sum(x>1e-12 for x in ds),'negative_seeds':sum(x < -1e-12 for x in ds),'ties':sum(abs(x)<=1e-12 for x in ds)})
 noise=[]
 for d in DATASETS:
  for model in MODELS:
   for c in CONDITIONS:
    rows=[r for r in long if r['scope']=='primary' and r['dataset']==d and r['model']==model and r['condition']==c];assert len(rows)==5
    row={'dataset':d,'model':model,'condition':c}
    for key in METRICS+['relative_drop_'+m for m in METRICS]:row[key+'_mean']=mean([r[key] for r in rows]);row[key+'_sample_std']=st.stdev([r[key] for r in rows])
    noise.append(row)
 return summary,deltas,noise

def charts(out,summary,deltas,noise,records):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import MaxNLocator, StrMethodFormatter
 import numpy as np
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#243e61','text.color':'#243e61','svg.fonttype':'none'})
 assets=out/'figures';assets.mkdir(exist_ok=True)
 def save(fig,name):
  for ext in ['png','svg']:fig.savefig(assets/f'{name}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
  plt.close(fig)
 colors={'deletion':'#148773','mixed':'#c88c17','substitution':'#2d80b3'}
 fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True,layout='constrained')
 for ax,d in zip(axes,DATASETS):
  for kind in colors:
   rows=[next(r for r in noise if r['dataset']==d and r['model']=='SR-GNN' and r['condition']==f'{kind}_{rate:.2f}') for rate in [.05,.1,.2]]
   ax.errorbar([5,10,20],[r['relative_drop_recall@20_mean'] for r in rows],yerr=[r['relative_drop_recall@20_sample_std'] for r in rows],label=kind.capitalize(),color=colors[kind],marker='o',capsize=3,lw=2)
  ax.set(title=LABELS[d],xlabel='Requested click corruption (%)',xticks=[5,10,20],ylim=(0,19));ax.grid(axis='y',alpha=.2)
 axes[0].set_ylabel('Relative Recall@20 decrease (%)');axes[0].legend(frameon=False)
 save(fig,'noise-sensitivity')
 fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
 for col,d in enumerate(DATASETS):
  for row,metric in enumerate(['recall@20','mrr@20']):
   ax=axes[row,col];variants=[m for m in MODELS if m not in {'SR-GNN','SASRec'}];y=np.arange(len(variants))
   for offset,split,color in [(-.13,'clean','#2d80b3'),(.13,'noisy','#149a7e')]:
    rr=[next(r for r in deltas if r['dataset']==d and r['model']==m and r['reference']=='SR-GNN' and r['metric']==split+'_'+metric) for m in variants]
    ax.errorbar([r['mean_delta_pp'] for r in rr],y+offset,xerr=[r['sample_std_delta_pp'] for r in rr],fmt='o',capsize=3,color=color,label=split.capitalize(),ms=4)
   ax.axvline(0,c='#718096',lw=1);ax.set_yticks(y,variants);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_title(LABELS[d]+' · '+('Recall@20' if row==0 else 'MRR@20'));ax.set_xlabel('Paired change vs. SR-GNN (pp)');ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.06),frameon=False,ncol=2)
 save(fig,'paired-effects')
 fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
 for ax,metric in zip(axes,['recall@20','mrr@20']):
  base=next(r for r in records if r['dataset']=='diginetica' and r['model']=='SR-GNN' and r['seed']==2028)
  ax.axhline(base['clean_'+metric],c='#718096',ls='--',label='SR-GNN reference')
  for model,color in [('Unmasked Uniform','#2d80b3'),('Unmasked Recency','#149a7e')]:
   for rounding,ls,marker in [('nearest','-','o'),('stochastic','--','s')]:
    rr=[next(r for r in records if r['dataset']=='diginetica' and r['model']==model and r['budget']==budget and r['rounding']==rounding and r['seed']==2028) for budget in [.1,.2]]
    ax.plot([10,20],[r['clean_'+metric] for r in rr],marker=marker,ls=ls,color=color,label=model.replace('Unmasked ','')+' · '+rounding)
  ax.set(xticks=[10,20],xlabel='Requested transition budget (%)',ylabel=metric.replace('recall','Recall').replace('mrr','MRR')+' (%)');ax.grid(alpha=.15)
 axes[0].legend(frameon=False,fontsize=7,loc='best');save(fig,'supporting-budget-rounding')
 fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
 for ax,d in zip(axes,DATASETS):
  rr=[next(r for r in summary if r['dataset']==d and r['model']==m) for m in MODELS]
  ax.barh(MODELS,[r['mean_epoch_seconds_mean'] for r in rr],xerr=[r['mean_epoch_seconds_sample_std'] for r in rr],color=['#546a86']*3+['#4c9e8f']*3,capsize=2);ax.invert_yaxis();ax.set_title(LABELS[d]);ax.set_xlabel('Recorded mean seconds/epoch');ax.grid(axis='x',alpha=.15)
 save(fig,'recorded-training-cost')

def make_tables(records,summary,deltas,noise,audit):
 lookup={(r['dataset'],r['model']):r for r in summary}
 def summary_cell(r,split,m):return f'{r[split+"_"+m+"_mean"]:.3f} ± {r[split+"_"+m+"_sample_std"]:.3f}'
 tables={}
 tables['DATA_TABLE']=table(['Processed quantity','Diginetica','RetailRocket'],[['Candidate items','42,068','45,967'],['Training prefix/target examples','679,395','646,173'],['Validation prefix/target examples','44,638','60,624'],['Test prefix/target examples','60,411','58,052'],['Validation / test days','7 / 7','14 / 14']])
 tables['ARTIFACT_TABLE']=table(['Dataset','HF dataset repository','Clean revision'],[['Diginetica','CSCI-566-SB/srgnn-processed-diginetica','ac9f069fb5305de9885a566301ddcc8f9317669e'],['RetailRocket','CSCI-566-SB/srgnn-processed-retailrocket','cb1487aa0566c97bc0b8a2def9a39f4fae45d8c6']])
 tables['MODEL_TABLE']=table(['Primary model','Training input / objective','SSL budget / rounding'],[['SR-GNN','Clean graphs; recommendation loss','Not applicable'],['SR-GNN-DA','Fixed click-deleted training prefixes; recommendation loss','Approx. 5% pooled training clicks; no SSL'],['SASRec','Clean sequences; full-catalog recommendation loss','Not applicable'],['Unmasked Recency','Clean recommendation + recency-view InfoNCE; all pairs','20%; nearest'],['Masked Recency','Same recency views; filter identical pairs','20%; nearest'],['Masked Uniform','Equal-weight edge views; filter identical pairs','20%; nearest']])
 tables['SUPPORT_COVERAGE']=table(['Additional variant / settings','Dataset','Seed','Runs'],[['Unmasked Uniform: 10% and 20%, each nearest and stochastic','Diginetica','2028','4'],['Unmasked Recency: 10%-nearest, 10%-stochastic, 20%-stochastic','Diginetica','2028','3'],['Masked Recency Substitution: 20%-nearest','Diginetica and RetailRocket','2028','2'],['Total additional runs','—','2028 only','9']])
 tables['HYPERPARAMS']=table(['Setting','SR-GNN / DA / SSL','SASRec'],[['Hidden size','100','100'],['Structure','1 GNN step; hybrid readout','2 attention blocks; 1 head; maxlen 50'],['Dropout','No extra SSL projection/dropout head','0.2'],['Batch size','100','128'],['Optimizer / learning rate','Adam / 0.001','Adam / 0.001'],['Weight decay','0.00001','0.00001'],['Learning-rate schedule','×0.1 every 3 epochs','×0.1 every 3 epochs'],['Epoch cap / patience','30 / 10','30 / 10'],['Checkpoint rule','Highest validation MRR@20','Highest validation MRR@20'],['SSL settings','λ=0.01; τ=0.2; γ=2; 10% or 20% budget','No SSL'],['Deterministic algorithms','Disabled in recorded configs','Disabled in recorded configs']])
 content=[]
 for d in DATASETS:
  content.append('**'+LABELS[d]+'.** Values are mean ± sample std across five runs.\n\n'+table(['Model','Clean R@20','Clean MRR@20','Noisy R@20','Noisy MRR@20'],[[m]+[summary_cell(lookup[d,m],split,metric) for split,metric in [('clean','recall@20'),('clean','mrr@20'),('noisy','recall@20'),('noisy','mrr@20')]] for m in MODELS]))
 tables['PRIMARY_TABLES']='\n\n'.join(content)
 tables['NDCG_TABLE']=table(['Dataset','Model','Clean NDCG@20','Mean noisy NDCG@20'],[[LABELS[d],m,summary_cell(lookup[d,m],'clean','ndcg@20'),summary_cell(lookup[d,m],'noisy','ndcg@20')] for d in DATASETS for m in MODELS])
 tables['DEGRADATION_TABLE']=table(['Dataset','Model','Relative Recall drop (%)','Relative MRR drop (%)'],[[LABELS[d],m,summary_cell(lookup[d,m],'drop','recall@20'),summary_cell(lookup[d,m],'drop','mrr@20')] for d in DATASETS for m in MODELS])
 tables['NOISE_TABLE']=table(['Dataset','SR-GNN corruption','Recall loss: 5%','Recall loss: 10%','Recall loss: 20%'],[[LABELS[d],kind.capitalize()]+[f'{r["relative_drop_recall@20_mean"]:.3f} ± {r["relative_drop_recall@20_sample_std"]:.3f}' for rate in [.05,.1,.2] for r in [next(r for r in noise if r['dataset']==d and r['model']=='SR-GNN' and r['condition']==f'{kind}_{rate:.2f}')]] for d in DATASETS for kind in ['deletion','mixed','substitution']])
 support=[r for r in records if r['scope']=='supporting']
 def setting(r):return r['model']+f' {100*r["budget"]:g}% / '+r['rounding']
 tables['SUPPORT_CLEAN']=table(['Dataset','Setting (all seed 2028)','R@20','MRR@20','NDCG@20'],[[LABELS[r['dataset']],setting(r)]+[fmt(r['clean_'+m]) for m in ['recall@20','mrr@20','ndcg@20']] for r in support])
 tables['SUPPORT_NOISY']=table(['Dataset / setting','Mean R@20','Mean MRR@20','Mean NDCG@20','R drop (%)','MRR drop (%)'],[[LABELS[r['dataset']]+' / '+setting(r)]+[fmt(r['noisy_'+m]) for m in ['recall@20','mrr@20','ndcg@20']]+[fmt(r['drop_'+m]) for m in ['recall@20','mrr@20']] for r in support])
 diag=[r for r in records if r['seed']==2028 and r['augmentation']!='none']
 tables['DIAGNOSTICS']=table(['Dataset / seed-2028 setting','Realized edits (%)','Zero-delete prefixes (%)','Distinct view pairs (%)'],[[LABELS[r['dataset']]+' / '+setting(r),fmt(r['first_epoch_realized_edit_percent'],2),fmt(r['first_epoch_zero_deletion_percent'],2),fmt(r['first_epoch_distinct_pair_percent'],2)] for r in diag])+'\nFirst-epoch values only. A dash means the diagnostic is not applicable or was not recorded; substitution records edited identities rather than deleted edges. Distinct-pair percentage differs from zero-deletion percentage.'
 tables['COST_TABLE']=table(['Dataset / primary model','Parameters','Epoch seconds (mean ± std)','Run minutes (mean ± std)','Peak allocation MiB (mean)'],[[LABELS[d]+' / '+m,f'{lookup[d,m]["parameter_count"]:,}',f'{lookup[d,m]["mean_epoch_seconds_mean"]:.1f} ± {lookup[d,m]["mean_epoch_seconds_sample_std"]:.1f}',f'{lookup[d,m]["runtime_seconds_mean"]/60:.1f} ± {lookup[d,m]["runtime_seconds_sample_std"]/60:.1f}',fmt(lookup[d,m]['peak_gpu_memory_mib_mean'],1)] for d in DATASETS for m in MODELS])
 content=[]
 for d in DATASETS:
  rr=sorted([r for r in records if r['dataset']==d],key=lambda r:(r['scope'],r['model'],r['budget'] or 0,r['rounding'],r['seed']))
  content.append('### '+LABELS[d]+' — '+str(len(rr))+' canonical runs\n\n'+table(['Model / setting','Seed','Clean R','Clean MRR','Noisy R','Noisy MRR','Best epoch'],[[(r['model'] if r['scope']=='primary' else setting(r)+' [support]'),r['seed']]+[fmt(r[k]) for k in ['clean_recall@20','clean_mrr@20','noisy_recall@20','noisy_mrr@20']]+[r['best_epoch']] for r in rr]))
 tables['RUN_TABLES']='\n\n'.join(content)
 content=[]
 for d in DATASETS:
  content.append('**'+LABELS[d]+'.** Mean ± sample std; noisy averages nine conditions.\n\n'+table(['Model','Clean R@10','Clean MRR@10','Clean N@10','Noisy R@10','Noisy MRR@10','Noisy N@10'],[[m]+[summary_cell(lookup[d,m],split,k) for split in ['clean','noisy'] for k in ['recall@10','mrr@10','ndcg@10']] for m in MODELS]))
 tables['CUTOFF10']='\n\n'.join(content)
 tables['HISTORICAL']=table(['Historical filename','Device','R@20','MRR@20','Runtime (s)','Run commit'],[[r['file'].rsplit('/',1)[1],r['device'],fmt(r['clean_recall@20']),fmt(r['clean_mrr@20']),fmt(r['runtime_seconds'],1),r['git_commit'][:7] if r['git_commit'] else 'Missing'] for r in audit['historical_records']])
 missing=sum(not r['git_commit'] for r in records);maxgap=max((r['absolute_gap'] for r in audit['result_clean_roundoff_differences']),default=0)
 tables['VERIFICATION']=table(['Audit field','Value'],[['Research source',audit['source_ref']],['Latest poster source reviewed',POSTER_REF],['Canonical completed runs','69 = 60 primary + 9 supporting'],['Run/condition observations','690 = 69 × (1 clean + 9 noisy)'],['Ranking scores in full condition export','4,140 = 690 × 6 metrics'],['Archived verification files outside canonical count','2'],['Unique dataset/condition evaluation identities',str(len(audit['shared_evaluation_hashes']))+'; shared within every compared condition'],['Canonical records missing a run commit',str(missing)],['Largest training-result vs. robustness-clean score difference',f'{maxgap:.3g} on the 0–1 scale'],['Training/checkpoint reruns for this report','None'],['Private data downloads for this report','None']])
 return tables

def inline(text):
 # Small dependency-free renderer for the report's deliberately simple Markdown.
 text=html.escape(text,quote=False)
 protected=[]
 def stash(value):protected.append(value);return f'\x00{len(protected)-1}\x00'
 text=re.sub(r'`([^`]+)`',lambda m:stash('<code>'+m[1]+'</code>'),text)
 text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:stash('<a href="'+html.escape(html.unescape(m[2]),quote=True)+'">'+m[1]+'</a>'),text)
 text=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',text)
 return re.sub('\x00(\\d+)\x00',lambda m:protected[int(m[1])],text)
def render_markdown(text,out):
 lines=text.splitlines();blocks=[];toc=[];i=0
 while i<len(lines):
  s=lines[i].strip()
  if not s:i+=1;continue
  if s.startswith('```'):
   code=[];i+=1
   while i<len(lines) and not lines[i].strip().startswith('```'):code.append(lines[i]);i+=1
   blocks.append('<pre><code>'+html.escape('\n'.join(code))+'</code></pre>');i+=1;continue
  h=re.match(r'^(#{1,3}) (.*)',s)
  if h:
   level=len(h[1]);title=h[2];slug=re.sub('[^a-z0-9]+','-',title.lower()).strip('-');blocks.append(f'<h{level} id="{slug}">{inline(title)}</h{level}>')
   if level==2:toc.append((slug,title))
   i+=1;continue
  image=re.fullmatch(r'!\[(.*)\]\(([^)]+)\)',s)
  if image:
   path=out/image[2];mime='image/svg+xml' if path.suffix=='.svg' else 'image/png';data=base64.b64encode(path.read_bytes()).decode()
   blocks.append(f'<figure><img alt="{html.escape(image[1],quote=True)}" src="data:{mime};base64,{data}"><figcaption>{inline(image[1])}</figcaption></figure>');i+=1;continue
  if s.startswith('|') and i+1<len(lines) and re.fullmatch(r'[| :\-]+',lines[i+1].strip()):
   rows=[]
   while i<len(lines) and lines[i].strip().startswith('|'):
    row=lines[i].strip()
    if not re.fullmatch(r'[| :\-]+',row):rows.append([c.strip() for c in row.strip('|').split('|')])
    i+=1
   cells=['<thead><tr>'+''.join('<th>'+inline(c)+'</th>' for c in rows[0])+'</tr></thead><tbody>']
   cells.extend('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in row)+'</tr>' for row in rows[1:]);cells.append('</tbody>')
   blocks.append('<div class="table-wrap'+(' keep-table' if len(rows)<=14 else '')+'"><table>'+''.join(cells)+'</table></div>');continue
  li=re.match(r'^(?:- |\d+\. )(.*)',s)
  if li:
   ordered=bool(re.match(r'^\d+\.',s));tag='ol' if ordered else 'ul';items=[]
   while i<len(lines) and (m:=re.match(r'^(?:- |\d+\. )(.*)',lines[i].strip())):items.append('<li>'+inline(m[1])+'</li>');i+=1
   blocks.append('<'+tag+'>'+''.join(items)+'</'+tag+'>');continue
  para=[s];i+=1
  while i<len(lines) and lines[i].strip() and not re.match(r'^(#|\||```|!\[|- |\d+\. )',lines[i].strip()):para.append(lines[i].strip());i+=1
  blocks.append('<p>'+inline(' '.join(para))+'</p>')
 nav=''.join('<a href="#'+slug+'">'+html.escape(title)+'</a>' for slug,title in toc)
 css='''@page{size:Letter;margin:.65in .62in .65in}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;background:#edf2f7;color:#263648;font:17px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}aside{position:fixed;inset:0 auto 0 0;width:260px;background:#163451;color:white;padding:28px 20px;overflow:auto}aside b{display:block;font-size:20px;line-height:1.35;margin-bottom:24px}aside a{display:block;color:#deebf6;text-decoration:none;padding:6px 5px;font-size:13px;line-height:1.4}.actions{display:flex;gap:10px;margin-bottom:24px}.actions button,.actions a{background:#173d62;color:white;border:0;border-radius:6px;padding:10px 15px;font-size:14px;text-decoration:none;cursor:pointer}main{margin:30px 38px 60px 292px;max-width:1100px;background:white;border:1px solid #d6e1ec;border-radius:12px;padding:44px 48px}h1{font-size:34px;line-height:1.2;letter-spacing:-.6px;color:#153957;margin:0 0 22px}h2{font-size:25px;color:#193f63;line-height:1.35;margin-top:44px;padding-top:18px;border-top:1px solid #dce5ef}h3{font-size:20px;color:#244966;line-height:1.4;margin-top:30px}p{margin:15px 0}strong{color:#193f63}a{color:#245f91;overflow-wrap:anywhere}li{margin:8px 0}.table-wrap{margin:22px 0;overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:12px;line-height:1.45;font-variant-numeric:tabular-nums}th,td{padding:9px 8px;border-bottom:1px solid #dbe3eb;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f8;color:#173e60;font-weight:650}tbody tr:nth-child(even){background:#fafcfe}code{font:14px/1.5 ui-monospace,Menlo,monospace;background:#f1f4f8;padding:2px 4px;overflow-wrap:anywhere}pre{background:#f2f6fa;border-left:3px solid #8ba7c2;padding:16px;overflow-x:auto;white-space:pre-wrap;font-size:13px;line-height:1.55}pre code{background:none;padding:0;font-size:inherit}figure{margin:28px 0;border:1px solid #dfe7ef;padding:14px;border-radius:5px}figure img{width:100%;height:auto;display:block}figcaption{font-size:13px;line-height:1.5;color:#576d83;margin-top:12px}.appendix{font-size:15px}@media(max-width:1000px){aside{display:none}main{margin:14px;padding:24px}h1{font-size:28px}}@media print{body{background:white;font:10.5pt/1.48 Arial,sans-serif;color:#172b40}aside,.actions{display:none}main{margin:0;padding:0;border:0;max-width:none}h1{font-size:24pt;line-height:1.2}h2{font-size:15pt;line-height:1.3;margin-top:22pt;padding-top:8pt;break-after:avoid}h3{font-size:12pt;margin-top:15pt;break-after:avoid}p{orphans:3;widows:3;margin:8pt 0}table{font-size:8pt;line-height:1.35}th,td{padding:5pt 4pt}tr{break-inside:avoid}.keep-table{break-inside:avoid}thead{display:table-header-group}.table-wrap{overflow:visible;margin:12pt 0}figure{break-inside:avoid;margin:16pt 0;padding:8pt}figcaption{font-size:8.5pt}code{font-size:8.5pt}pre{break-inside:avoid;font-size:8pt;padding:10pt}pre code{font-size:8pt}a{color:inherit;text-decoration:none}h2[id^="appendix"]{break-before:page}h2[id="abstract"]{margin-top:12pt}h2[id="final-report-complete-repeated-seed-study-and-supporting-ablations"]{border:0;margin-top:0;font-size:14pt;padding:0}}
'''
 return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SR-GNN — Final Research Report</title><style>'+css+'</style></head><body><aside><b>Final research report</b><p>69 canonical runs<br>60 repeated-seed + 9 supporting</p>'+nav+'</aside><main><div class="actions"><button onclick="window.print()">Print / save PDF</button><a href="final-report.md">Markdown source</a><a href="run-inventory.csv">Run inventory</a></div>'+''.join(blocks)+'</main></body></html>'

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source-ref',default=SOURCE_REF);ap.add_argument('--output-dir',type=Path,default=Path('final-report'));ap.add_argument('--skip-figures',action='store_true');args=ap.parse_args();out=args.output_dir;out.mkdir(exist_ok=True,parents=True)
 ref=git('rev-parse',args.source_ref).decode().strip();records,long,histories,configs,audit=read_records(ref);summary,deltas,noise=summarize(records,long)
 for name,rows in [('run-inventory',records),('all-condition-results',long),('primary-summary',summary),('paired-effects',deltas),('condition-summary',noise),('supporting-ablations',[r for r in records if r['scope']=='supporting']),('historical-records',audit['historical_records']),('training-history',histories)]:csvwrite(out/(name+'.csv'),rows)
 stratified=[]
 for r in records:
  if r['seed']!=2028 or r['model'] not in ['SR-GNN','SR-GNN-DA','SASRec']:continue
  path=f"experiments/{r['run_id']}/stratified_length_results.json";raw=git('show',f'{ref}:{path}');groups=json.loads(raw)
  assert sum(x['count'] for x in groups.values())==(60411 if r['dataset']=='diginetica' else 58052)
  for bucket,v in groups.items():stratified.append({'run_id':r['run_id'],'dataset':r['dataset'],'model':r['model'],'seed':2028,'bucket':bucket,'minimum_prefix_length':v['min_length'],'maximum_prefix_length':v['max_length'],'examples':v['count'],'fraction':v['fraction'],**{m:100*v[m] for m in METRICS}})
  audit['record_files'].append({'path':path,'sha256':hashlib.sha256(raw).hexdigest()})
 assert len(stratified)==18
 csvwrite(out/'stratified-length-results.csv',stratified)
 (out/'run-configurations.json').write_text(json.dumps(configs,indent=2)+'\n')
 audit['training_history_rows']=len(histories);audit['stratified_result_rows']=len(stratified)
 audit['generated_date']='2026-12-01';audit['poster_ref']=POSTER_REF;audit['software_notes']='Recorded software/hardware are retained per run; no model training or private artifact download is performed by this builder.'
 (out/'source-records.json').write_text(json.dumps(audit,indent=2)+'\n')
 if not args.skip_figures:charts(out,summary,deltas,noise,records)
 text=(Path(__file__).parent/'report-template.md').read_text()
 tables=make_tables(records,summary,deltas,noise,audit)
 tables['STRATIFIED_TABLE']=table(['Dataset / model','Prefix group','Examples','R@20','MRR@20','NDCG@20'],[[LABELS[r['dataset']]+' / '+r['model'],r['bucket'],f"{r['examples']:,}"]+[fmt(r[m]) for m in ['recall@20','mrr@20','ndcg@20']] for r in stratified])
 for key,value in tables.items():text=text.replace('{{'+key+'}}',value)
 assert not re.search(r'\{\{[A-Z_]+\}\}',text)
 (out/'final-report.md').write_text(text);page=render_markdown(text,out);(out/'final-report.html').write_text(page)
 print(json.dumps({'source_ref':ref,'canonical_runs':len(records),'primary_runs':sum(r['scope']=='primary' for r in records),'supporting_runs':sum(r['scope']=='supporting' for r in records),'condition_rows':len(long),'primary_summary_rows':len(summary),'paired_effect_rows':len(deltas),'missing_run_commits':sum(not r['git_commit'] for r in records),'clean_roundoff_differences':len(audit['result_clean_roundoff_differences']),'report_words':len(text.split()),'html_bytes':len(page.encode())},indent=2))
if __name__=='__main__':main()
