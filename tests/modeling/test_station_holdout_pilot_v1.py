import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from test_station_holdout_development_v1 import FakeTrain
from station_holdout_development_v1 import DevelopmentView,FoldSpec,atomic_json,balanced_fit_schedule,schedule_manifest,sha256,digest_json
from station_holdout_pilot_contract_v1 import (checkpoint_binding,evaluation_selection,validate_checkpoint_metadata,
    validate_schedule,verified_checkpoint_marker)


class PilotContracts(unittest.TestCase):
    def setUp(self):
        self.base=FakeTrain()
        self.spec=FoldSpec('holdout_s0',('s1','s2','s3','s4'),'s0','primary_core','p','s','m')
        self.fit=DevelopmentView(self.base,self.spec,'fit')
        self.held=DevelopmentView(self.base,self.spec,'heldout')

    def test_selection_is_metadata_only_capped_and_repeatable(self):
        selected=evaluation_selection(self.held,seed=9)
        self.assertEqual(selected,evaluation_selection(self.held,seed=9))
        self.assertEqual(selected['example_count'],3)
        self.assertTrue(all(e['station_id']=='s0' for e in selected['examples']))
        self.assertEqual(self.base.target_reads,[])
        with self.assertRaises(PermissionError):evaluation_selection(self.fit,seed=9)

    def test_schedule_rejects_crossed_station_wrong_budget_or_seed(self):
        schedule=schedule_manifest(self.fit,balanced_fit_schedule(self.fit,batch_size=2,num_batches=6,seed=9),batch_size=2,seed=9)
        self.assertEqual(len(validate_schedule(self.fit,schedule,steps=6,batch_size=2,seed=9)),6)
        for change in ('station','seed','budget'):
            modified=copy.deepcopy(schedule)
            if change=='station':modified['batches'][0]['examples'][0]['station_id']='s0'
            if change=='seed':modified['seed']=10
            if change=='budget':modified['batches'].pop()
            with self.assertRaises(ValueError):validate_schedule(self.fit,modified,steps=6,batch_size=2,seed=9)

    def test_checkpoint_excludes_wrong_fold_objective_and_exposure(self):
        binding=checkpoint_binding('protocol','identity',self.spec,'v','schedule','scaler',2000)
        checkpoint={**binding,'step':4,'seen_station_counts':{'s1':4,'s2':4}}
        validate_checkpoint_metadata(checkpoint,binding)
        for key,value in [('prediction_type','epsilon'),('fold_identity',{}),('warm_start_from_old_checkpoint',True),
                          ('step',2001),('seen_station_counts',{'s0':8}),('seen_station_counts',{'s1':7})]:
            with self.assertRaises(ValueError):validate_checkpoint_metadata({**checkpoint,key:value},binding)

    def test_checkpoint_marker_binds_bytes_and_cannot_escape_directory(self):
        binding=checkpoint_binding('protocol','identity',self.spec,'v','schedule','scaler',2000)
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            self.assertIsNone(verified_checkpoint_marker(folder,binding))
            path=folder/'checkpoint_0000250.pt';path.write_bytes(b'fixture-checkpoint')
            marker={'binding_sha256':digest_json(binding),'step':250,'checkpoint_file':path.name,'checkpoint_sha256':sha256(path)}
            atomic_json(folder/'latest.json',marker)
            self.assertEqual(verified_checkpoint_marker(folder,binding),marker)
            path.write_bytes(b'altered')
            with self.assertRaises(ValueError):verified_checkpoint_marker(folder,binding)
            atomic_json(folder/'latest.json',{**marker,'checkpoint_file':'../escape.pt'})
            with self.assertRaises(ValueError):verified_checkpoint_marker(folder,binding)


try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'Torch unavailable locally; codec smoke is mandatory before Colab training')
class TorchResumeSmoke(unittest.TestCase):
    def test_adamw_next_step_resume_is_identical(self):
        from train_station_holdout_pilot_v1 import checkpoint_codec_smoke
        self.assertTrue(checkpoint_codec_smoke(torch))


if __name__=='__main__':unittest.main()
