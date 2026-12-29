import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from next_research_pilot_v2 import (np,masks,redact,linear,episodes,event_scores,
    correlation_error,lag_curve,wis,energy_score,physics_applicability,features)
from next_research_feasibility_v2 import packing,components


class MeasurementContracts(unittest.TestCase):
    def test_mask_rates_and_shared_channel_pattern(self):
        for days in [12,15,18]:
            m=masks(2880,days,[1,4],'fixture')
            for q in m.values():
                self.assertEqual(int(q.sum()),days*96*2)
                np.testing.assert_array_equal(q[:,1],q[:,4])
                self.assertFalse(q[[0,-1]].any())
            a=np.flatnonzero(m['block'][:,1])
            self.assertTrue((np.diff(a)==1).all())
            self.assertGreater(np.sum(np.diff(np.flatnonzero(m['scattered'][:,1]))>1),1)

    def test_hidden_value_cannot_change_model_features(self):
        y=np.arange(2880*5,dtype=float).reshape(2880,5)
        q=masks(2880,18,[2,4],'fixture')['block']
        poison=y.copy();poison[q]=-1e12
        a,av=redact(y,q);b,bv=redact(poison,q)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(av,bv)
        for method in ['calendar_ridge','multichannel_ridge','without_temperature_ridge']:
            np.testing.assert_array_equal(features(a,av,np.ones((2880,5)),2,np.zeros(5),np.ones(5),method),
                                          features(b,bv,np.ones((2880,5)),2,np.zeros(5),np.ones(5),method))

    def test_ablation_removes_visibility_as_well_as_values(self):
        x=np.ones((100,5));q=np.zeros_like(x,dtype=bool)
        v,m=redact(x,q,remove=[0]);self.assertFalse(m[:,0].any());self.assertFalse(v[:,0].any())

    def test_linear_recovers_known_ramp_and_refuses_missing_boundary(self):
        y=np.repeat(np.arange(10,dtype=float)[:,None],5,axis=1)
        q=np.zeros_like(y,dtype=bool);q[2:8]=True
        v,m=redact(y,q);np.testing.assert_allclose(linear(v,m),y)
        m[0,0]=False
        with self.assertRaises(ValueError):linear(v,m)

    def test_transitive_overlap_is_not_window_count(self):
        starts=[0,20,40,80]
        self.assertEqual(components(starts,width=30),2)
        self.assertEqual(packing(starts,width=30),[0,40,80])
        self.assertEqual(packing(starts,width=30,embargo=15),[0,80])

    def test_known_peak_shift_and_amplitude(self):
        y=np.zeros(120);y[30:35]=[2,4,8,4,2]
        p=np.zeros(120);p[34:39]=[3,6,12,6,3]
        r=event_scores(y,p,1)
        self.assertEqual(r['matched'],1)
        self.assertEqual(r['peak_time_mae_hours'],1)
        self.assertEqual(r['peak_magnitude_mae'],4)
        self.assertEqual(r['duration_mae_hours'],0)
        self.assertEqual(r['false_alarms'],0)

    def test_event_miss_false_alarm_and_censoring(self):
        y=np.zeros(300);y[10:16]=3
        p=np.zeros(300);p[250:256]=3
        r=event_scores(y,p,1)
        self.assertEqual((r['missed'],r['false_alarms']),(1,1))
        y[:4]=4
        self.assertTrue(episodes(y,1)[0]['censored'])
        self.assertEqual(event_scores(y,y,1)['complete_matches'],1)

    def test_dips_use_lower_tail(self):
        y=np.zeros(120);y[20:25]=[-2,-4,-8,-4,-2]
        r=event_scores(y,y,-1,sign=-1)
        self.assertEqual(r['matched'],1);self.assertEqual(r['peak_magnitude_mae'],0)

    def test_lag_sign_and_constant_support(self):
        a=np.random.default_rng(5).normal(size=700);b=np.r_[np.zeros(4),a[:-4]]
        self.assertEqual(lag_curve(a,b,np.ones(700,bool))['peak_abs_lag_minutes'],60)
        y=np.ones((200,5))
        self.assertIsNone(correlation_error(y,y,np.ones(200,bool))['mean_pair_absolute_correlation_error'])

    def test_known_wis_and_non_nested_rejection(self):
        q=np.array([[-2,-1,0,1,2]],float)
        self.assertAlmostEqual(wis(np.array([0.]),q)[0],0.28)
        self.assertAlmostEqual(wis(np.array([3.]),q)[0],2.08)
        with self.assertRaises(ValueError):wis(np.array([0.]),q[:,::-1])

    def test_joint_scenario_axis_and_perfect_score(self):
        y=np.arange(20,dtype=float).reshape(4,5)
        self.assertEqual(energy_score(y,np.stack([y,y,y])),0)
        with self.assertRaises(ValueError):energy_score(y,np.zeros((4,5,3)))

    def test_missing_physics_context_is_not_zero_violations(self):
        result=physics_applicability({})
        self.assertEqual(result['status'],'not_evaluable');self.assertIsNone(result['violations'])
        result=physics_applicability(dict(temperature=20,pressure=1013,salinity_or_conductance=0,
                                         units_verified=True,time_aligned=False,available_at_verified=True))
        self.assertEqual(result['status'],'not_evaluable')


if __name__=='__main__':unittest.main()
