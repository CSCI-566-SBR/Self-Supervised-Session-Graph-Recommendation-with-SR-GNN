"""Render report tables from audited CSV exports; never trains or alters metrics."""
import csv
from pathlib import Path
P=Path(__file__).resolve().parent
T=P/'tables'
def read(n):
    with (P/n).open() as f:return list(csv.DictReader(f))
def esc(s):
    return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
def f(x,n=3):return f'{float(x):.{n}f}' if x not in ('',None) else '--'
def pm(r,k):return f(r[k+'_mean'])+r'$\pm$'+f(r[k+'_sample_std'])
def table(name,head,rows,spec=None,long=False,caption=None):
    spec=spec or 'l'+'r'*(len(head)-1)
    out=[]
    if long:
        out=[r'\begin{longtable}{'+spec+'}',r'\caption{'+caption+r'}\\',r'\toprule',' & '.join(head)+r'\\',r'\midrule',r'\endfirsthead',r'\toprule',' & '.join(head)+r'\\',r'\midrule',r'\endhead',r'\bottomrule\endfoot']
    else:out=[r'\begin{tabular}{'+spec+'}',r'\toprule',' & '.join(head)+r'\\',r'\midrule']
    out+=[' & '.join(map(str,row))+r'\\' for row in rows]
    out += [r'\end{longtable}' if long else r'\bottomrule\end{tabular}']
    (T/(name+'.tex')).write_text('\n'.join(out)+'\n')
primary=read('primary-summary.csv'); runs=read('run-inventory.csv'); supp=read('supporting-ablations.csv')
def ds(r):return 'Digi.' if r['dataset']=='diginetica' else 'Retail'
def model(r):return {'Unmasked Recency':'U-Rec','Masked Recency':'M-Rec','Masked Uniform':'M-Uni','Unmasked Uniform':'U-Uni','Masked Recency Substitution':'M-Rec-Sub'}.get(r['model'],r['model'])
def setting(r):
    return model(r)+((' '+f(float(r['budget'])*100,0)+r'\% '+r['rounding'][0].upper()) if r['budget'] else '')
table('data-summary',['Quantity','Diginetica','RetailRocket'],[['Items','42,068','45,967'],['Training examples','679,395','646,173'],['Validation examples','44,638','60,624'],['Test examples','60,411','58,052'],['Val./test window','7/7 days','14/14 days']], 'lrr')
table('hyperparameters',['Setting','SR-GNN family','SASRec'],[['Hidden dimension','100','100'],['Layers/steps','1 GNN step','2 blocks, 1 head'],['Maximum length','Untruncated','50'],['Dropout','No extra SSL head','0.2'],['Batch size','100','128'],['Adam learning rate','0.001','0.001'],['Weight decay',r'$10^{-5}$',r'$10^{-5}$'],['LR decay',r'$\times0.1$/3 epochs',r'$\times0.1$/3 epochs'],['Cap / patience','30 / 10','30 / 10']], 'lll')
table('primary-results',['Dataset','Model','Clean R@20','Clean MRR@20','Noisy R@20','Noisy MRR@20'],[[ds(r),esc(r['model']),*[pm(r,k) for k in ['clean_recall@20','clean_mrr@20','noisy_recall@20','noisy_mrr@20']]] for r in primary], 'llrrrr')
table('supporting-results',['Dataset','Variant','Budget','Round','Clean R','Clean MRR','Noisy R','Noisy MRR'],[[ds(r),model(r),f(float(r['budget'])*100,0)+r'\%',r['rounding'][0].upper(),*[f(r[k]) for k in ['clean_recall@20','clean_mrr@20','noisy_recall@20','noisy_mrr@20']]] for r in supp], 'llrlrrrr')
table('secondary-results',['Data','Model','Clean R@10','Clean MRR@10','Clean N@20','Noisy R@10','Noisy MRR@10','Noisy N@20'],[[ds(r),model(r),*[pm(r,k) for k in ['clean_recall@10','clean_mrr@10','clean_ndcg@20','noisy_recall@10','noisy_mrr@10','noisy_ndcg@20']]] for r in primary], 'llrrrrrr')
table('relative-drop',['Data','Model','Recall@10','MRR@10','NDCG@10','Recall@20','MRR@20','NDCG@20'],[[ds(r),model(r),*[pm(r,'drop_'+m) for m in ['recall@10','mrr@10','ndcg@10','recall@20','mrr@20','ndcg@20']]] for r in primary], 'llrrrrrr')
table('run-register',['Data','Configuration','Seed','Clean R','Clean MRR','Noisy R','Noisy MRR','Best/run epochs'],[[ds(r),setting(r),r['seed'],*[f(r[k]) for k in ['clean_recall@20','clean_mrr@20','noisy_recall@20','noisy_mrr@20']],r['best_epoch']+'/'+r['epochs_run']] for r in sorted(runs,key=lambda r:(r['dataset'],r['model'],r['budget'],r['rounding'],r['seed']))], 'llrrrrrr',True,'All 69 canonical completed runs. R/MRR are at 20; noisy scores average nine conditions. U/M mean unmasked/masked; Rec/Uni/Sub mean recency/uniform/substitution; N/S mean nearest/stochastic rounding. Epoch indices follow the recorded runner.')
table('supporting-extra',['Data','Configuration','Clean N@20','Noisy N@20','R drop','MRR drop','N drop'],[[ds(r),setting(r),*[f(r[k]) for k in ['clean_ndcg@20','noisy_ndcg@20','drop_recall@20','drop_mrr@20','drop_ndcg@20']]] for r in supp], 'llrrrrr')
diag=[r for r in runs if r['seed']=='2028' and r['augmentation']!='none']
table('view-diagnostics',['Data','Configuration',r'Edited (\%)',r'Zero deletion (\%)',r'Distinct pair (\%)'],[[ds(r),setting(r),*[f(r[k],2) for k in ['first_epoch_realized_edit_percent','first_epoch_zero_deletion_percent','first_epoch_distinct_pair_percent']]] for r in diag], 'llrrr')
table('costs',['Data','Model','Parameters','Epoch sec.','Total sec.','Peak MiB'],[[ds(r),model(r),f"{int(r['parameter_count']):,}",pm(r,'mean_epoch_seconds'),pm(r,'runtime_seconds'),pm(r,'peak_gpu_memory_mib')] for r in primary], 'llrrrr')
cond=[r for r in read('condition-summary.csv') if r['model']=='SR-GNN']
table('backbone-conditions',['Data','Condition','R@20','MRR@20','NDCG@20',r'Relative R loss (\%)'],[[ds(r),esc(r['condition']),*[pm(r,k) for k in ['recall@20','mrr@20','ndcg@20','relative_drop_recall@20']]] for r in cond], 'llrrrr')
table('stratified',['Data','Model','Prefix bucket','Examples','R@20','MRR@20','NDCG@20'],[[ds(r),model(r),r['bucket'],r['examples'],*[f(r[k]) for k in ['recall@20','mrr@20','ndcg@20']]] for r in read('stratified-length-results.csv')], 'lllrrrr')
table('historical',['Device','Seed','Clean R@20','Clean MRR@20','Runtime sec.'],[[r['device'],r['seed'],*[f(r[k]) for k in ['clean_recall@20','clean_mrr@20','runtime_seconds']]] for r in read('historical-records.csv')], 'lrrrr')
assert len(runs)==69 and len(supp)==9 and len(primary)==12
print('Rendered 13 tables from 69 audited run records.')
