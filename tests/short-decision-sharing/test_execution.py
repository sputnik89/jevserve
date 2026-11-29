"""Forward-level checks with the pinned tokenizer and a small CPU backbone."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BENCHMARK = REPO / 'src'
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(REPO / 'experiments/short-decision-sharing'))
from executors import DecisionExecution, STRATEGIES
from jevbench.contract import validate_response


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jevbench.gpu_workloads import tokenizer_tools
        cls.tokenizer, cls.upstream, _ = tokenizer_tools(REPO / 'models/nanojev')

    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        torch.manual_seed(12)
        config = Qwen3Config(vocab_size=len(self.tokenizer), hidden_size=32, intermediate_size=48,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=8, max_position_embeddings=8192, use_cache=False)
        config._attn_implementation = 'sdpa'
        model = self.upstream.load_decision_model_class()(Qwen3Model(config), 'attention').eval()
        with torch.no_grad():
            model.set_output.weight.normal_(std=0.02)
        self.p = SimpleNamespace(model=model, tokenizer=self.tokenizer, limit=8192,
                                 device=torch.device('cpu'), precision='fp32')
        self.row = {'id':'first', 'states':[{'id':'s', 'text':'The repository contains a test file. ' * 25,
                    'questions':[{'id':'q', 'kind':'choice', 'instructions':'Choose the next useful action.',
                    'candidates':[{'id':'a','text':'Read the file'}, {'id':'b','text':'Run all relevant tests now'},
                                  {'id':'c','text':'Finish'}]}]}]}

    def equivalent(self, row, actual, expected):
        self.assertEqual(validate_response(row, actual[row['id']]), validate_response(row, expected[row['id']]))
        for key,value in expected[row['id']]['s']['q'].items():
            self.assertLessEqual(abs(value-actual[row['id']]['s']['q'][key]),1e-5)

    def reference(self,row,order='state-first'):
        return DecisionExecution(self.p,self.upstream,STRATEGIES[0],order).predict([row])

    def test_ragged_candidates_microbatch_and_sharing_match_both_orders(self):
        for order in ('state-first','question-first'):
            for count in (2,3,5):
                row=copy.deepcopy(self.row)
                row['states'][0]['questions'][0]['candidates']=[{'id':str(i),'text':'Do '+('another action '*(i+1))} for i in range(count)]
                expected=self.reference(row,order)
                for strategy in STRATEGIES[1:]:
                    engine=DecisionExecution(self.p,self.upstream,strategy,order,8192 if strategy==STRATEGIES[3] else 0,2)
                    self.equivalent(row,engine.predict([row]),expected)
                    self.assertEqual(engine.trace[-1]['candidate_paths'],count)
                    engine.clear()

    def test_boolean_preserves_original_head_and_has_no_intra_request_saving(self):
        from jevbench.nanojev import pack_requests, unpack_response
        import torch
        for order in ('state-first', 'question-first'):
            row=copy.deepcopy(self.row)
            row['states'][0]['questions']=[{'id':'q','kind':'boolean','instructions':'Is a test file present?','candidates':[{'id':'false','text':'No'},{'id':'true','text':'Yes'}]}]
            expected=self.reference(row,order)
            self.assertEqual(set(expected[row['id']]['s']['q']), {'false','true'})
            if order == 'state-first':
                from jevbench.ordering import prepare_ordered_examples
                payload,mapping=pack_requests([row])
                examples=self.upstream.prepare_examples(payload,self.tokenizer,self.p.limit)
                with torch.inference_mode():
                    logits,_=self.p.model(examples,self.tokenizer.pad_token_id)
                answer=self.upstream.answer_from_probabilities(examples[0],logits[0,:2].softmax(-1).tolist())
                native=unpack_response([row],mapping,{'states':[{'id':examples[0]['state_id'],'answers':{examples[0]['qid']:answer}}]})
                self.equivalent(row,expected,native)
            for strategy in STRATEGIES:
                engine=DecisionExecution(self.p,self.upstream,strategy,order,8192 if strategy==STRATEGIES[3] else 0,2)
                self.equivalent(row,engine.predict([row]),expected)
                followup=copy.deepcopy(row);followup['id']='boolean-next'
                self.equivalent(followup,engine.predict([followup]),self.reference(followup,order))
                trace=engine.trace[-1]
                self.assertEqual(trace['candidate_paths'],1)
                self.assertEqual(trace['within_request_tokens_avoided'],0)
                self.assertEqual(trace['historical_reused_tokens'],trace['prefix_tokens'] if strategy==STRATEGIES[3] else 0)
                engine.clear()

    def test_boolean_history_is_immutable_and_failure_clears(self):
        import torch
        row=copy.deepcopy(self.row)
        row['states'][0]['questions']=[{'id':'q','kind':'boolean','instructions':'Is a test file present?','candidates':[{'id':'false','text':'No'},{'id':'true','text':'Yes'}]}]
        engine=DecisionExecution(self.p,self.upstream,STRATEGIES[3],cache_tokens=8192)
        engine.predict([row]);history=engine.history
        frozen=[(layer.keys.clone(),layer.values.clone()) for layer in history['cache'].layers]
        followup=copy.deepcopy(row);followup['id']='followup'
        shapes=[]
        handle=self.p.model.backbone.register_forward_pre_hook(lambda m,a,k:shapes.append(list(k['input_ids'].shape)),with_kwargs=True)
        engine.predict([followup]);handle.remove()
        self.assertEqual(len(shapes),1)
        self.assertEqual(shapes[0][0],1)
        for layer,(keys,values) in zip(history['cache'].layers,frozen):
            self.assertTrue(torch.equal(layer.keys,keys));self.assertTrue(torch.equal(layer.values,values))
        followup['id']='failure'
        with patch('jevserve.execution.validate_response',side_effect=ValueError('injected')):
            with self.assertRaises(ValueError):engine.predict([followup])
        self.assertIsNone(engine.history)
        self.assertEqual(engine.pool.allocator.occupied,0)

    def test_forward_shapes_budget_immutable_history_and_cold_reset(self):
        import torch
        for capacity in (32,8192):
            engine=DecisionExecution(self.p,self.upstream,STRATEGIES[3],cache_tokens=capacity)
            shapes=[]
            handle=self.p.model.backbone.register_forward_pre_hook(
                lambda m,a,k:shapes.append(list(k['input_ids'].shape)),with_kwargs=True)
            engine.predict([self.row])
            prefix=engine.trace[-1]['prefix_tokens']
            self.assertEqual(shapes[0],[1,prefix])
            self.assertEqual(shapes[1][0],3)
            history=engine.history
            frozen=[(l.keys.clone(),l.values.clone()) for l in history['cache'].layers]
            second=copy.deepcopy(self.row);second['id']='second'
            expected=self.reference(second)
            shapes.clear()
            self.equivalent(second,engine.predict([second]),expected)
            self.assertEqual(engine.trace[-1]['historical_reused_tokens'],min(prefix,capacity))
            self.assertEqual(engine.trace[-1]['historical_source_request'],'first')
            if capacity>=prefix:self.assertEqual(len(shapes),1)
            else:self.assertEqual(shapes[0],[1,prefix-capacity])
            for layer,(key,value) in zip(history['cache'].layers,frozen):
                self.assertTrue(torch.equal(layer.keys,key));self.assertTrue(torch.equal(layer.values,value))
            engine.clear();shapes.clear();engine.predict([second])
            self.assertEqual(shapes[0],[1,prefix])
            self.assertEqual(engine.trace[-1]['historical_reused_tokens'],0)
            handle.remove();engine.clear()

    def test_publication_waits_for_validation_and_failure_clears(self):
        engine=DecisionExecution(self.p,self.upstream,STRATEGIES[3],cache_tokens=8192)
        engine.predict([self.row]);old=engine.history
        row=copy.deepcopy(self.row);row['id']='next'
        original=validate_response
        def check(r,out):
            self.assertIs(engine.history,old)
            return original(r,out)
        with patch('jevserve.execution.validate_response',side_effect=check):engine.predict([row])
        self.assertEqual(engine.history['request_id'],'next')
        row['id']='failure'
        with patch('jevserve.execution.validate_response',side_effect=ValueError('injected')):
            with self.assertRaisesRegex(ValueError,'injected'):engine.predict([row])
        self.assertIsNone(engine.history)
        self.assertEqual(engine.pool.allocator.occupied,0)
        self.assertEqual(self.p.model.backbone.config._attn_implementation,'sdpa')

    def test_edits_and_token_accounting(self):
        for strategy in STRATEGIES[2:]:
            engine=DecisionExecution(self.p,self.upstream,strategy,cache_tokens=64 if strategy==STRATEGIES[3] else 0)
            for step in range(3):
                row=copy.deepcopy(self.row);row['id']=str(step)
                if step==1:row['states'][0]['questions'][0]['candidates'][0]['text']='Use a different tool'
                if step==2:row['states'][0]['text']='A changed opening. '+row['states'][0]['text']
                expected=self.reference(row)
                self.equivalent(row,engine.predict([row]),expected)
                trace=engine.trace[-1]
                self.assertEqual(trace['path_tokens'],trace['computed_tokens']+trace['historical_reused_tokens']+trace['within_request_tokens_avoided'])
                self.assertLessEqual(trace['retained_tokens'],engine.cache_tokens)
                if strategy==STRATEGIES[2]:self.assertEqual(trace['historical_reused_tokens'],0)
            engine.clear()

    def test_driver_resets_trajectories_and_rejects_invalid_provenance(self):
        from run import replay, validate_trace
        from jevbench.memory import CpuMonitor
        rows=[]
        for i in range(4):
            row=copy.deepcopy(self.row);row.update(id=str(i),family='fixture',gold=None,
                metadata={'episode_id':str(i//2),'step':i%2,'episode_steps':2})
            rows.append(row)
        engine=DecisionExecution(self.p,self.upstream,STRATEGIES[3],cache_tokens=8192)
        adapter=SimpleNamespace(clear_request_cache=engine.clear,
            reset_execution_diagnostics=lambda:engine.trace.clear(),
            predict_batch=engine.predict,execution_diagnostics=lambda:{'reads':engine.trace})
        config={'strategy':STRATEGIES[3],'cache_tokens':8192}
        result=replay(rows,adapter,CpuMonitor(),config)
        self.assertTrue(result['complete'])
        self.assertEqual([r['cold'] for r in result['requests']],[True,False,True,False])
        self.assertEqual([r['historical_source_request'] for r in engine.trace],[None,'0',None,'2'])
        self.assertIsNone(engine.history)
        for field,value in [('historical_source_request','1'),('historical_reused_tokens',999999),('retained_tokens',8193)]:
            traces=copy.deepcopy(engine.trace);traces[1][field]=value
            with self.assertRaises(ValueError):validate_trace(rows,traces,config)

    def test_development_comparison_detects_drift_and_missing_candidates(self):
        from run import compare_records
        reference={'r':{'decoded':{'s':{'q':'a'}},'response':{'s':{'q':{'a':0.8,'b':0.2}}}}}
        altered=copy.deepcopy(reference)
        altered['r']['response']['s']['q'].update(a=0.7,b=0.3)
        error,disagreements=compare_records(altered,reference)
        self.assertGreater(error,1e-5);self.assertEqual(disagreements,0)
        del altered['r']['response']['s']['q']['b']
        with self.assertRaises(ValueError):compare_records(altered,reference)


if __name__=='__main__':unittest.main()
