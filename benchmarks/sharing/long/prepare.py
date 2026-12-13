#!/usr/bin/env python3
"""Reproduce frozen long-context pilot and freeze disjoint tuning trajectories."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from backend.workloads.decisions import (SHA256,DATASET,REVISION,scan_block,scanner,select_windows,render,path_lengths)
from backend.contract import digest,read_json,write_json
from backend.model.nanojev import verify_bundle,bundle_hash
from backend.workloads.io import freeze
from benchmarks.common.inputs import LONG


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard', type=Path, help='Download the pinned test shard if omitted');p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    import pyarrow.parquet as pq
    hashes=verify_bundle(args.checkpoint,metadata_only=True)
    if args.shard is None:
        from huggingface_hub import hf_hub_download
        from backend.workloads.decisions import SHARD
        args.shard = Path(hf_hub_download(DATASET, SHARD, revision=REVISION, repo_type='dataset'))
    if digest(args.shard)!=SHA256:raise ValueError('Pinned shard hash mismatch')
    args.out.mkdir(parents=True,exist_ok=False)
    limit=read_json(args.checkpoint/'config.json')['max_length']
    blocks=[range(i,min(i+32,pq.read_metadata(args.shard).num_row_groups)) for i in range(0,pq.read_metadata(args.shard).num_row_groups,32)]
    groups=defaultdict(list);locations={};counts=Counter();scanned=0
    with ProcessPoolExecutor(args.workers) as pool:
        for entries,subtotal in pool.map(scan_block,blocks,repeat(args.shard),repeat(args.checkpoint),repeat(limit)):
            counts.update(subtotal)
            for key,step,ordinal,rid,longest,group in entries:
                groups[key].append((step,ordinal,rid,longest));locations[rid]=group
            scanned+=len(entries)
            print(f'Scanned {scanned} decisions',flush=True)
    windows=select_windows(groups,count=29)
    selected={rid for window in windows for rid in window}
    file,tokenizer,length=scanner(args.shard,args.checkpoint)
    records={}
    for batch in file.iter_batches(row_groups=sorted({locations[rid] for rid in selected}),batch_size=32):
        records.update((row['id'],render(row)) for row in batch.to_pylist() if row['id'] in selected)
    for name,subset in [('pilot',windows[:25]),('development',windows[25:])]:
        ordered=[]
        for window in subset:
            for step,rid in enumerate(window):
                row=records[rid]
                row['metadata']['path_lengths']=path_lengths(row,length,tokenizer)
                row['metadata'].update(episode_id=window[0],step=step,episode_steps=len(window))
                ordered.append(row)
        manifest=freeze(ordered,args.out/name,{'dataset':DATASET,'revision':REVISION,'split':'test',
            'shard_sha256':SHA256,'tokenizer_sha256':bundle_hash(hashes,'tokenizer/'),
            'license':'CC-BY-4.0','max_length':limit,'windows':subset,'counts':dict(counts),
            'selection':'Top 25 trajectories by best four consecutive eligible decisions, matching original pilot' if name=='pilot' else
                        'Next four ranked trajectories after the fixed 25-trajectory pilot; no evaluation trajectories; no output-based selection'})
        if manifest['requests_sha256'] != LONG[name]:
            raise ValueError(f'Reconstructed {name} differs from the paper workload')
        print(name,manifest['requests_sha256'],manifest['families'],flush=True)
    write_json(args.out/'preparation.json',{'source_hash':digest(__file__),'scanned':scanned,'counts':dict(counts),
                                           'pilot_hash_verified':True,'trajectory_disjoint':True})

if __name__=='__main__':main()
