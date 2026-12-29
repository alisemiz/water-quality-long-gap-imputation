import copy,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from test_station_holdout_prediction_artifacts_v1 import fixture
from interpolation_anchor_prediction_artifacts_v1_1 import (
    assemble,case_binding,commit_completed_run,header,sample_seed,target_layout,
    verify_case,write_case,ANCHOR_POLICY_SHA256)
from station_holdout_development_v1 import read_json,sha256

def details(kind):
    return {'condition_sha256':'c'*64,'raw_target_draws_sha256':'d'*64 if kind=='anchor_v' else None,
        'raw_draws_saved':False,'samples_per_example':100 if kind=='anchor_v' else None,
        'physical_inverse_checked':True,'linear_quantile_oracle_checked':kind=='anchor_v',
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'anchor_usage':{'target_channel_draws':2,'two_boundary_draws':2,'median_fallback_draws':0},
        'boundaries_by_channel':{'00010':{'available':True},'00300':{'available':True}},
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added','raw_center_added_once':True}

class AnchorPredictionArtifactTests(unittest.TestCase):
    def test_model_policy_coordinates_seed_and_schema_bound(self):
        _,meta=fixture()
        v=case_binding('run','fold','anchor_v',meta,{'checkpoint_sha256':'a'},'selection','scaler')
        point=case_binding('run','fold','anchor_tcn',meta,{'checkpoint_sha256':'b'},'selection','scaler')
        self.assertEqual(v['sampling_seed'],sample_seed('fold',meta['example_id']))
        self.assertIsNone(point['sampling_seed'])
        self.assertEqual(v['anchor_policy_sha256'],ANCHOR_POLICY_SHA256)
        self.assertEqual(header('anchor_v')[-5:],['q05','q25','q50','q75','q95'])
        self.assertEqual(header('anchor_tcn')[-1],'prediction')
        with self.assertRaises(ValueError):header('v')

    def test_resume_rejects_csv_corruption_and_anchor_decode_audit_changes(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','anchor_v',meta,{'checkpoint_sha256':'a'},'selection','scaler')
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);rows=[[*key,1,2,3,4,5] for key,_ in layout]
            marker=write_case(folder,binding,meta,'anchor_v',rows,details('anchor_v'))
            self.assertEqual(verify_case(folder,binding,meta,'anchor_v'),marker)
            for mode in ('coordinate','policy','model','boundary'):
                with self.subTest(mode=mode):
                    bad=copy.deepcopy(marker)
                    if mode=='coordinate':bad['details']['raw_center_added_once']=False
                    if mode=='boundary':bad['details']['anchor_usage']['median_fallback_draws']=1
                    if mode=='policy':bad['binding']['anchor_policy_sha256']='old'
                    if mode=='model':bad['binding']['model']='v'
                    (folder/'complete.json').write_text(json.dumps(bad),encoding='utf-8')
                    with self.assertRaises(ValueError):verify_case(folder,binding,meta,'anchor_v')
            (folder/'complete.json').write_text(json.dumps(marker),encoding='utf-8')
            (folder/'predictions.csv').write_text('changed',encoding='utf-8')
            with self.assertRaises(ValueError):verify_case(folder,binding,meta,'anchor_v')

    def test_bad_keys_quantiles_or_physical_decode_cannot_commit(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','anchor_v',meta,{},'selection','scaler')
        for mode in ('missing','duplicate','nonmonotone','center','count'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                rows=[[*key,1,2,3,4,5] for key,_ in layout];audit=details('anchor_v')
                if mode=='missing':rows.pop()
                if mode=='duplicate':rows[1]=rows[0]
                if mode=='nonmonotone':rows[0][-1]=0
                if mode=='center':audit['raw_center_added_once']=False
                if mode=='count':audit['anchor_usage']['two_boundary_draws']=0
                with self.assertRaises(ValueError):write_case(folder,binding,meta,'anchor_v',rows,audit)
                self.assertFalse((Path(folder)/'complete.json').exists())

    def test_assembled_receipt_and_completed_result_immutable(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','anchor_tcn',meta,{},'selection','scaler')
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);case=folder/'cases'/meta['example_id']
            write_case(case,binding,meta,'anchor_tcn',[[*key,3] for key,_ in layout],details('anchor_tcn'))
            manifest=assemble(folder,[meta],'anchor_tcn',{meta['example_id']:binding},
                view_identity_sha='held',identity_sha='run',selection_sha='selection',checkpoint={})
            self.assertEqual(manifest['contract_id'],'station_holdout_target_free_predictions_v1')
            self.assertEqual(manifest['model'],'anchor_tcn')
            self.assertEqual(manifest['prediction_row_count'],2)
            completion={'artifacts':[{'sha':'a'}]}
            report={'status':'done','identity_sha256':'run','artifacts':[{'sha':'a','fresh_case_count':1,'resumed_case_count':0}],
                'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'old_absolute_or_interpolation_predictions_regenerated':False,
                'conversion_smoke_passed':True}
            original=commit_completed_run(folder,completion,report);before=sha256(folder/'report.json')
            repeated=commit_completed_run(folder,completion,{**report,'artifacts':[{'sha':'a','fresh_case_count':0,'resumed_case_count':1}]})
            self.assertEqual(original,repeated);self.assertEqual(before,sha256(folder/'report.json'))
            with self.assertRaises(ValueError):commit_completed_run(folder,completion,{**report,'anchor_policy_sha256':'other'})

    def test_real_prediction_conversion_nonzero_anchor_oracle(self):
        try:import torch,numpy as np
        except ImportError:self.skipTest('Torch/NumPy unavailable locally; mandatory conversion smoke in Colab')
        from generate_interpolation_anchor_predictions_v1_1 import conversion_smoke
        self.assertTrue(conversion_smoke(torch,np))

if __name__=='__main__':unittest.main()
