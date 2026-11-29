#!/usr/bin/env python3
"""Reproduce frozen long-context pilot and freeze disjoint tuning trajectories."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1] / 'src'))
from jevbench.decisions import (SHA256,DATASET,REVISION,scan_block,scanner,select_windows,render,path_lengths)
from jevbench.contract import digest,read_json,write_json
from jevbench.nanojev import verify_bundle,bundle_hash
from jevbench.workloads import freeze
EXPECTED='cc2ae4dd3b2ca89526af617e8c2e388400a031e230d66ecb73dbd9b0c54b631f'


def main():
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    hashes=verify_bundle(args.checkpoint,metadata_only=True)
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
        if name=='pilot' and manifest['requests_sha256']!=EXPECTED:
            raise ValueError('Reconstructed pilot differs from expected historical request hash')
        print(name,manifest['requests_sha256'],manifest['families'],flush=True)
    write_json(args.out/'preparation.json',{'source_hash':digest(__file__),'scanned':scanned,'counts':dict(counts),
                                           'pilot_hash_verified':True,'trajectory_disjoint':True})

if __name__=='__main__':main()
