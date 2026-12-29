import array,copy,json,sys,tempfile,unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from multistation_dataset import CHANNEL_CODES,ModelInputs
from station_holdout_development_v1 import read_json,sha256
from station_holdout_prediction_artifacts_v1 import (assemble,case_binding,commit_completed_run,interpolate_visible,
    linear_quantile,sample_seed,target_layout,verify_case,verify_csv,write_case)


def fixture():
    values=array.array('d',[2.0]*15);visible=bytearray([1]*15);mask=bytearray(15)
    for i in (5,7):values[i]=float('nan');visible[i]=0;mask[i]=1
    values[0],values[10],values[2],values[12]=1.0,5.0,10.0,14.0
    inputs=ModelInputs((3,5),CHANNEL_CODES,values,visible,mask,bytearray(15),bytearray(15))
    meta={'station_id':'s0','example_id':'example_0','window_steps':3,'window_start_utc':'2020-01-01T00:00:00Z',
        'mask_start_utc':'2020-01-01T00:15:00Z','masked_steps_per_channel':1,'parameter_codes':['00300','00010']}
    return inputs,meta


class PredictionArtifactTests(unittest.TestCase):
    def test_layout_and_interpolation_only_use_visible_channel_boundaries(self):
        inputs,meta=fixture()
        layout,values,bounds=interpolate_visible(inputs,meta)
        self.assertEqual([k[3] for k,_ in layout],['00010','00300'])
        self.assertEqual([i for _,i in layout],[5,7])
        self.assertEqual(values,[3.0,12.0])
        self.assertTrue(bounds['00300']['available'])
        inputs.input_mask[0]=0;inputs.values_raw[0]=float('nan')
        _,values,bounds=interpolate_visible(inputs,meta)
        self.assertEqual(values,[None,12.0])
        self.assertFalse(bounds['00010']['available'])

    def test_misaligned_mask_or_leaked_blackout_value_is_rejected(self):
        inputs,meta=fixture()
        for mode in ('grid','mask','visible','raw'):
            changed=copy.deepcopy(inputs);record=copy.deepcopy(meta)
            if mode=='grid':record['mask_start_utc']='2020-01-01T00:16:00Z'
            if mode=='mask':changed.artificial_mask[7]=0
            if mode=='visible':changed.input_mask[5]=1
            if mode=='raw':changed.values_raw[5]=9.0
            with self.assertRaises(ValueError):target_layout(record,changed)

    def test_committed_case_csv_hash_keys_and_quantile_order_guard_resume(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','v',meta,{'checkpoint_sha256':'a','model_state_sha256':'b'},'selection','scaler')
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            rows=[[*key,1,2,3,4,5] for key,_ in layout]
            marker=write_case(folder,binding,meta,'v',rows,{})
            self.assertEqual(verify_case(folder,binding,meta,'v'),marker)
            with self.assertRaises(ValueError):verify_case(folder,{**binding,'checkpoint_sha256':'other'},meta,'v')
            (folder/'predictions.csv').write_text('changed',encoding='utf-8')
            with self.assertRaises(ValueError):verify_case(folder,binding,meta,'v')
        for mode in ('missing','duplicate','nonmonotone'):
            with tempfile.TemporaryDirectory() as folder:
                rows=[[*key,1,2,3,4,5] for key,_ in layout]
                if mode=='missing':rows.pop()
                if mode=='duplicate':rows[1]=rows[0]
                if mode=='nonmonotone':rows[0][-1]=0
                with self.assertRaises(ValueError):write_case(folder,binding,meta,'v',rows,{})
                self.assertFalse((Path(folder)/'complete.json').exists())

    def test_unavailable_interpolation_cannot_hide_a_fallback(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','interpolation',meta,{},'selection','scaler')
        with tempfile.TemporaryDirectory() as folder:
            marker=write_case(folder,binding,meta,'interpolation',[[*layout[0][0],'',0],[*layout[1][0],12,1]],{})
            self.assertEqual(marker['csv_checks']['available_row_count'],1)
            with self.assertRaises(ValueError):write_case(folder,binding,meta,'interpolation',[[*layout[0][0],0,0],[*layout[1][0],12,1]],{})

    def test_complete_fold_and_completed_run_are_immutable(self):
        inputs,meta=fixture();layout=target_layout(meta,inputs)
        binding=case_binding('run','fold','deterministic_tcn',meta,{'checkpoint_sha256':'a','model_state_sha256':'b'},'selection','scaler')
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);case=folder/'cases'/meta['example_id']
            write_case(case,binding,meta,'deterministic_tcn',[[*key,3] for key,_ in layout],{})
            manifest=assemble(folder,[meta],'deterministic_tcn',{meta['example_id']:binding},view_identity_sha='held',identity_sha='run',selection_sha='selection',checkpoint={'checkpoint_sha256':'a','model_state_sha256':'b'})
            self.assertEqual(manifest['prediction_row_count'],2)
            completion={'artifacts':[{'sha':'a'}]}
            report={'status':'done','identity_sha256':'run','artifacts':[{'sha':'a','fresh_case_count':1,'resumed_case_count':0}]}
            first=commit_completed_run(folder,completion,report);before=sha256(folder/'report.json')
            second=commit_completed_run(folder,completion,{**report,'artifacts':[{'sha':'a','fresh_case_count':0,'resumed_case_count':1}]})
            self.assertEqual(first,second);self.assertEqual(before,sha256(folder/'report.json'))
            with self.assertRaises(ValueError):commit_completed_run(folder,{'artifacts':[{'sha':'different'}]},report)

    def test_frozen_sampling_seed_and_linear_rank(self):
        import hashlib
        expected=int.from_bytes(hashlib.sha256(b'pilot_sample_v1|20261212|fold|case').digest()[:8],'big')%2**63
        self.assertEqual(sample_seed('fold','case'),expected)
        self.assertAlmostEqual(linear_quantile(list(range(100)),.05),4.95)
        self.assertEqual(linear_quantile(list(range(100)),.5),49.5)


try:
    import torch,numpy as np
except ImportError:
    torch=None;np=None

@unittest.skipIf(torch is None,'Torch/NumPy unavailable locally; synthetic conversion smoke is mandatory in Colab')
class ConversionSmokeTest(unittest.TestCase):
    def test_real_conversion_path_matches_known_physical_quantiles(self):
        from generate_station_holdout_predictions_v1 import conversion_smoke
        self.assertTrue(conversion_smoke(torch,np))


if __name__=='__main__':unittest.main()
