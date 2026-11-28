"""Portable launcher for fixed repaired-v1 jobs. Never tunes against references."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'peerj_exact_reproduction/attention_repair_v1/source'
EXPERTS = {'HLN': 3, 'MB': 2, 'SIM': 1}
INPUTS = {
    'HLN': ('HLN', 'GT_labels.txt', ['adata_RNA.h5ad', 'adata_ADT.h5ad']),
    'MB': ('Mouse_Brain', 'MB_cluster.txt', ['adata_RNA.h5ad', 'adata_peaks_normalized.h5ad']),
    'SIM': ('Simulation', 'GT.txt', ['adata_RNA.h5ad', 'adata_ADT.h5ad', 'adata_ATAC.h5ad']),
}

def jobs_for(phase, datasets, seeds):
    jobs = []
    for dataset in datasets:
        experts = EXPERTS[dataset]
        if phase in ['main', 'all']:
            for seed in seeds:
                jobs.append(dict(dataset=dataset, seed=seed, encoder='gat', fusion='moe', num_experts=experts, family='mage', contrastive_weight=.5, diversity_weight=0.))
        if phase in ['controls', 'all']:
            for fusion, count in [('mlp', 1), ('matched', experts)]:
                for seed in seeds:
                    jobs.append(dict(dataset=dataset, seed=seed, encoder='gat', fusion=fusion, num_experts=count, family='mage', contrastive_weight=.5, diversity_weight=0.))
        if phase == 'baselines':
            for encoder, fusion, count, family, contrastive in [('gcn', 'moe', experts, 'mage', .5), ('gcn', 'mlp', 0, 'praga', 0.)]:
                for seed in seeds:
                    jobs.append(dict(dataset=dataset, seed=seed, encoder=encoder, fusion=fusion, num_experts=count, family=family, contrastive_weight=contrastive, diversity_weight=0.))
        if phase == 'sensitivity':
            for count in [1, 2, 3, 4, 6]:
                jobs.append(dict(dataset=dataset, seed=2024, encoder='gat', fusion='moe', num_experts=count, family='mage', contrastive_weight=.5, diversity_weight=0.))
            if dataset == 'HLN':
                for c in [0., .1, .5]:
                    for d in [0., .005, .05]:
                        jobs.append(dict(dataset=dataset, seed=2024, encoder='gat', fusion='moe', num_experts=3, family='mage', contrastive_weight=c, diversity_weight=d))
    return list({json.dumps(j, sort_keys=True): j for j in jobs}.values())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['main', 'controls', 'sensitivity', 'baselines', 'all'], default='main', help='all means main+fusion controls; sensitivity and baselines are explicit separate phases')
    parser.add_argument('--dataset', choices=['HLN', 'MB', 'SIM', 'all'], default='all')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(2024, 2034)))
    parser.add_argument('--data-root', type=Path, default=ROOT/'Data')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/reproduction')
    parser.add_argument('--dry-run', action='store_true', help='Print fixed jobs without importing training dependencies or starting training')
    parser.add_argument('--analyze', action='store_true', help='Record expert analysis and interpretation exports')
    args = parser.parse_args()
    datasets = list(EXPERTS) if args.dataset == 'all' else [args.dataset]
    jobs = jobs_for(args.phase, datasets, args.seeds)
    print(json.dumps(dict(phase=args.phase, jobs=len(jobs), data_root=str(args.data_root.resolve()), output=str(args.output.resolve()), configurations=jobs), indent=2))
    if args.dry_run:
        return
    data_root = args.data_root.resolve()
    for dataset in datasets:
        folder, gt, files = INPUTS[dataset]
        for filename in files+[gt]:
            if not (data_root/folder/filename).is_file():
                raise FileNotFoundError('Download data first: '+str(data_root/folder/filename))
    for key in list(os.environ):
        if key.startswith('MAGE_DIAGNOSTIC_'):
            os.environ.pop(key)
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]='1'
    sys.path.insert(0, str(SOURCE))
    import revision_run as runner
    output = args.output.resolve()
    runner.JSON_DIR=output/'json';runner.LABEL_DIR=output/'labels';runner.LOG_DIR=output/'logs'
    for dataset in datasets:
        folder, gt, _ = INPUTS[dataset]
        runner.DATASETS[dataset]['file_fold']=(data_root/folder).as_posix()+'/'
        runner.DATASETS[dataset]['gt_path']=str(data_root/folder/gt)
    failures=[]
    for config in jobs:
        job=runner.base_job(**config, analyze=args.analyze)
        if args.analyze:
            os.environ['MAGE_INTERPRET_EXPORT']=str(output/'interpretation'/runner.tag(job))
        else:
            os.environ.pop('MAGE_INTERPRET_EXPORT',None)
        runner.run_job(job, need_analysis=args.analyze)
        path=runner.json_path(job)
        try:
            record=json.loads(path.read_text(encoding='utf-8'))
            valid=all(__import__('math').isfinite(float(record[k])) for k in ['ari','nmi'])
        except (OSError,ValueError,KeyError):
            valid=False
        if not valid:
            failures.append(runner.tag(job))
    (output/'launcher_summary.json').write_text(json.dumps(dict(requested=len(jobs),failed=failures),indent=2),encoding='utf-8')
    if failures:
        raise SystemExit('Some runs failed; inspect launcher_summary.json and logs. Failures are not replaced by reference scores.')

if __name__=='__main__':
    main()
