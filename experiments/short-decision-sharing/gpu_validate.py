#!/usr/bin/env python3
"""Full-checkpoint CUDA preflight on tiny unlabeled correctness fixtures."""
import argparse,copy,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1] / 'src'))
from jevbench.contract import validate_response,write_json
from jevbench.nanojev import NanoJevExecutor
from jevbench.memory import MemoryLedger
from executors import DecisionExecution,STRATEGIES


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base=NanoJevExecutor({'checkpoint_dir':args.checkpoint,'precision':'fp32','batch_questions':1,'seed':0},MemoryLedger())
    original={'id':'cold','states':[{'id':'s','text':'Files and tools are available in the repository. '*64,
              'questions':[{'id':'q','kind':'choice','instructions':'Choose an action.',
              'candidates':[{'id':'a','text':'Read a file'},{'id':'b','text':'Run the existing tests'}, {'id':'c','text':'Finish'}]}]}]}
    rows=[copy.deepcopy(original) for _ in range(3)]
    rows[1]['id']='followup';rows[2]['id']='edit';rows[2]['states'][0]['text']='Changed. '+rows[2]['states'][0]['text']
    for i in range(3):
        row=copy.deepcopy(rows[i]);row['id']='boolean-'+row['id']
        row['states'][0]['questions']=[{'id':'q','kind':'boolean','instructions':'Are files available?','candidates':[{'id':'false','text':'No'},{'id':'true','text':'Yes'}]}]
        rows.append(row)
    error=0.;checks=[]
    for order in ('state-first','question-first'):
        reference=DecisionExecution(base.predictor,base.upstream,STRATEGIES[0],order)
        expected=[reference.predict([row]) for row in rows]
        for strategy,cap in [(STRATEGIES[1],0),(STRATEGIES[2],0),(STRATEGIES[3],128),(STRATEGIES[3],8192)]:
            engine=DecisionExecution(base.predictor,base.upstream,strategy,order,cap,2)
            for row,target in zip(rows,expected):
                actual=engine.predict([row])
                if validate_response(row,actual[row['id']])!=validate_response(row,target[row['id']]):raise ValueError('CUDA decoded mismatch')
                for key,value in target[row['id']]['s']['q'].items():
                    delta=abs(value-actual[row['id']]['s']['q'][key]);error=max(error,delta)
                    if delta>1e-5:raise ValueError(f'CUDA probability error {delta}')
            checks.append({'order':order,'strategy':strategy,'cache_tokens':cap,'traces':engine.trace})
            engine.clear()
    write_json(args.out,{'passed':True,'max_probability_error':error,'checks':checks,'executor':base.metadata(),
                        'gpu_uuid':str(torch.cuda.get_device_properties(0).uuid)})
    print('CUDA preflight passed; max probability error',error,flush=True)

if __name__=='__main__':main()
