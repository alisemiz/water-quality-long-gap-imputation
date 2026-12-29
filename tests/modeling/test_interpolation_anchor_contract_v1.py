import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from multistation_dataset import parse_utc
from interpolation_anchor_pilot_contract_v1 import (
    boundary_prefix,checkpoint_binding,validate_checkpoint_metadata)

class AnchorContractTests(unittest.TestCase):
    def test_boundary_prefix_reads_flags_without_numeric_target_access(self):
        meta={'station_id':'s','source_dataset_index':0,'example_id':'e','view_index':0}
        class Station:
            grid_start_utc=parse_utc('2020-01-01T00:00:00Z')
            eligible_by_channel=[[1]*8,[0,0,1,1,1,1,1,1]]+[[0]*8 for _ in range(3)]
            @property
            def targets_by_channel(self):raise AssertionError('Blackout values must not be read')
        record={'window_start_utc':'2020-01-01T00:00:00Z','mask_start_utc':'2020-01-01T00:30:00Z',
                'window_steps':8,'masked_steps_per_channel':4,'parameter_codes':['00010','00095']}
        base=SimpleNamespace(examples=[('s',record)],stations={'s':Station()})
        fit=SimpleNamespace(metadata_at=lambda i:meta,fold=SimpleNamespace(fit_station_ids=('s',)))
        batches=[{'examples':[meta,meta]}]*2
        total={'target_channel_draws':8,'two_boundary_draws':4,'median_fallback_draws':4}
        prefix=boundary_prefix(base,fit,batches,total)
        self.assertEqual(prefix[-1],total)
        self.assertEqual(prefix[1],{k:v//2 for k,v in total.items()})
        self.assertEqual(prefix[0],dict.fromkeys(total,0))
        with self.assertRaises(ValueError):boundary_prefix(base,fit,batches,dict.fromkeys(total,0))
        fit.fold.fit_station_ids=('other',)
        with self.assertRaises(ValueError):boundary_prefix(base,fit,batches,total)

    def test_new_checkpoint_semantics_exclude_absolute_model_and_other_fold(self):
        fold=SimpleNamespace(identity=lambda:{'fold_id':'f','fit_station_ids':['a','b','c','d'],'heldout_station_id':'e'})
        expected=checkpoint_binding('p','i',fold,'anchor_v','s','sc',2000)
        record={**expected,'step':250,'seen_station_counts':{'a':500},
                'anchor_usage':{'target_channel_draws':700,'two_boundary_draws':699,'median_fallback_draws':1}}
        validate_checkpoint_metadata(record,expected)
        for key,value in (('prediction_type','v'),('anchor_policy_sha256','wrong'),
                          ('model','v'),('protocol_sha256','old'),('warm_start_from_old_checkpoint',True)):
            bad=copy.deepcopy(record);bad[key]=value
            with self.assertRaises(ValueError):validate_checkpoint_metadata(bad,expected)
        bad=copy.deepcopy(record);bad['seen_station_counts']={'e':500}
        with self.assertRaises(ValueError):validate_checkpoint_metadata(bad,expected)
        bad=copy.deepcopy(record);bad['anchor_usage']['two_boundary_draws']=700
        with self.assertRaises(ValueError):validate_checkpoint_metadata(bad,expected)

if __name__=='__main__':unittest.main()
