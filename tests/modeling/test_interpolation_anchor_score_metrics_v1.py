import array,copy,csv,json,math,sys,tempfile,unittest,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/modeling'))
from station_holdout_development_v1 import read_json,sha256
from interpolation_anchor_prediction_artifacts_v1_1 import assemble,case_binding,header,target_layout,write_case
from interpolation_anchor_pilot_contract_v1 import MODELS as NEW_MODELS
from test_interpolation_anchor_prediction_artifacts_v1_1 import details
from interpolation_anchor_scoring_metrics_v1 import (METRICS,RAW_METRICS,MODELS,build_summary,cell_metrics,fold_means,make_strata,score_csv)
from score_interpolation_anchor_pilot_v1 import OUTPUT_FILES,TargetGuard,VerifiedInputs,package_results,verify_prediction_files

def meta(number=0):
    return {'station_id':f's{number}','example_id':f'e_{number}','window_family':'short','pattern_id':'single_00010',
        'masked_steps_per_channel':1,'parameter_codes':['00010'],'window_steps':3,
        'window_start_utc':'2020-01-01T00:00:00Z','mask_start_utc':'2020-01-01T00:15:00Z'}

def example(fold,kind,eid,error,steps=1,available=True):
    metrics=cell_metrics(0,error,1,[error-2,error-1,error,error+1,error+2] if kind in ('epsilon','v','anchor_v') else None)
    if not available:metrics={k:None for k in (*METRICS,*RAW_METRICS)}
    return {'fold_id':fold,'model':kind,'station_id':fold,'example_id':eid,'window_family':'short',
        'pattern_id':'single_00010','masked_steps_per_channel':steps,'parameter_code':'00010',
        'selected_target_cell_count':steps,'scored_target_cell_count':steps if available else 0,
        'available':available,'fit_iqr_raw':1,**metrics}

class FrozenMetricTests(unittest.TestCase):
    def test_actual_anchored_quantile_csv_matches_frozen_v_metric_path(self):
        from station_holdout_scoring_metrics_v1 import score_csv as old_score_csv
        m=meta();key=target_layout(m)[0][0]
        targets=array.array('d',[999]*15);targets[5]=3
        mask=bytearray(15);mask[5]=1
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'predictions.csv'
            with path.open('w',encoding='utf-8',newline='') as handle:
                writer=csv.writer(handle);writer.writerow(header('anchor_v'))
                writer.writerow([*key,-2,-1,0,1,2])
            args=(path,[m],{m['example_id']:(targets,mask)})
            new=score_csv(*args,'anchor_v',{'00010':2},'fold')
            old=old_score_csv(*args,'v',{'00010':2},'fold')
            self.assertAlmostEqual(new[0]['wis'],1.04)
            self.assertAlmostEqual(new[0]['nmae'],1.5)
            self.assertEqual(new[0]['coverage90'],0)
            new[0]['model']='v';self.assertEqual(new,old)

    def test_known_wis_central_tails_inclusive_coverage_and_bias(self):
        central=cell_metrics(0,0,2,[-2,-1,0,1,2])
        self.assertAlmostEqual(central['wis_raw'],.28);self.assertAlmostEqual(central['wis'],.14)
        self.assertEqual(central['coverage50'],1);self.assertEqual(central['coverage90'],1)
        tail=cell_metrics(3,0,2,[-2,-1,0,1,2])
        self.assertAlmostEqual(tail['wis'],1.04);self.assertEqual(tail['nmae'],1.5)
        self.assertEqual(tail['signed_bias_iqr'],-1.5);self.assertEqual(tail['coverage90'],0)
        boundary=cell_metrics(2,0,2,[-2,-1,0,1,2])
        self.assertEqual(boundary['coverage90'],1);self.assertEqual(boundary['coverage50'],0)
        self.assertIsNone(cell_metrics(3,5,2)['wis'])

    def test_invalid_scale_or_quantiles_cannot_produce_scores(self):
        for scale,quantiles in [(0,None),(float('nan'),None),(1,[-2,1,0,1,2]),(1,[-2,-1,float('nan'),1,2])]:
            with self.assertRaises(ValueError):cell_metrics(3,0,scale,quantiles)

    def test_nonzero_window_offset_and_loss_mask_only_are_scored(self):
        m=meta();key=target_layout(m)[0][0]
        targets=array.array('d',[999]*15);targets[5]=3
        mask=bytearray(15);mask[5]=1
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'predictions.csv'
            with path.open('w',encoding='utf-8',newline='') as handle:
                writer=csv.writer(handle);writer.writerow(header('anchor_tcn'));writer.writerow([*key,5])
            rows=score_csv(path,[m],{m['example_id']:(targets,mask)},'anchor_tcn',{'00010':2},'fold')
            self.assertEqual(rows[0]['nmae'],1);self.assertEqual(rows[0]['signed_bias_raw'],2)
            bad=bytearray(mask);bad[0]=1
            with self.assertRaises(ValueError):score_csv(path,[m],{m['example_id']:(targets,bad)},'anchor_tcn',{'00010':2},'fold')

    def test_equal_examples_then_strata_not_target_cells_or_example_pool(self):
        rows=[example('f','deterministic_tcn','a',1),example('f','deterministic_tcn','b',3),
              example('f','deterministic_tcn','c',10,steps=100)]
        strata=make_strata(rows);fold=fold_means(strata)[0]
        self.assertEqual(sorted(r['nmae'] for r in strata),[2,10])
        self.assertEqual(fold['nmae'],6)

    def test_equal_four_core_stations_and_bad_river_separate(self):
        specs=[{'fold_id':f'f{i}','fold_identity':{'reporting_group':'primary_core'}} for i in range(4)]
        specs.append({'fold_id':'bad','fold_identity':{'reporting_group':'supplemental_partial_channel'}})
        rows=[]
        for kind in MODELS:
            for i in range(4):rows.append(example(f'f{i}',kind,f'e{i}',i+1,steps=10**i))
            rows.append(example('bad',kind,'bad',999))
        summary,_=build_summary(rows,specs)
        for row in summary['primary_core_station_macro']:self.assertEqual(row['nmae'],2.5)
        for row in summary['supplemental_partial_channel_station_macro']:self.assertEqual(row['nmae'],999)

    def test_interpolation_common_support_contrast_pairs_same_examples(self):
        specs=[{'fold_id':'f','fold_identity':{'reporting_group':'primary_core'}}]
        rows=[]
        for kind in MODELS:
            rows.append(example('f',kind,'available',2 if kind=='interpolation' else 1))
            rows.append(example('f',kind,'missing',0 if kind=='interpolation' else 100,available=kind!='interpolation'))
        summary,_=build_summary(rows,specs)
        eps=next(r for r in summary['primary_core_station_macro'] if r['model']=='epsilon')
        self.assertEqual(eps['nmae'],50.5)
        self.assertEqual(summary['common_support_point_contrasts'][0]['primary_core_mean_nmae_difference'],-1)
        self.assertFalse(summary['confidence_intervals_computed'])

class ScoringGateTests(unittest.TestCase):
    def test_result_zip_contains_verified_tables_and_rejects_external_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in OUTPUT_FILES:(root/name).write_text('fixture '+name,encoding='utf-8')
            report={'output_artifacts':[{'path':name,'sha256':sha256(root/name)} for name in OUTPUT_FILES]}
            (root/'report.json').write_text(json.dumps(report),encoding='utf-8')
            package_results(root,report)
            with zipfile.ZipFile(root/'results.zip') as archive:
                self.assertEqual(set(archive.namelist()),{'report.json',*OUTPUT_FILES})
                for item in report['output_artifacts']:
                    import hashlib
                    self.assertEqual(hashlib.sha256(archive.read(item['path'])).hexdigest(),item['sha256'])
            with self.assertRaises(ValueError):package_results(root,{'output_artifacts':[{'path':'../outside'}]})

    def test_target_guard_denies_early_outside_duplicate_and_forged_proof(self):
        calls=[];guard=TargetGuard(lambda i:calls.append(i) or i,{1,2})
        with self.assertRaises(PermissionError):guard(1)
        with self.assertRaises(PermissionError):guard.unlock({})
        with self.assertRaises(PermissionError):VerifiedInputs({},None,None)
        self.assertEqual(calls,[])
        import score_interpolation_anchor_pilot_v1 as module
        # Exercise the supported guard after a factory-issued private token;
        # this unit fixture is synthetic, not authorization for real targets.
        guard.unlock(VerifiedInputs({},None,None,_token=module._TOKEN))
        self.assertEqual(guard(1),1)
        with self.assertRaises(PermissionError):guard(1)
        with self.assertRaises(PermissionError):guard(3)
        self.assertEqual(guard(2),2);self.assertEqual(calls,[1,2])

    def test_all_ten_real_csvs_are_required_and_checked_without_target_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);report={'artifacts':[]};expected={};metas={}
            calls=[];guard=TargetGuard(lambda i:calls.append(i),{0})
            for number in range(5):
                fold=f'f{number}';m=meta(number);metas[fold]=[m];key=target_layout(m)[0][0]
                for kind in NEW_MODELS:
                    checkpoint={} if kind=='interpolation' else {'checkpoint_sha256':'a','model_state_sha256':'b'}
                    binding=case_binding('identity',fold,kind,m,checkpoint,'selection','scaler')
                    rows=[[*key,1,2,3,4,5]] if kind in ('epsilon','v','anchor_v') else [[*key,3,1]] if kind=='interpolation' else [[*key,3]]
                    artifact=root/fold/kind
                    audit=details(kind)
                    audit['anchor_usage']={'target_channel_draws':1,'two_boundary_draws':1,'median_fallback_draws':0}
                    audit['boundaries_by_channel']={'00010':{'available':True}}
                    write_case(artifact/'cases'/m['example_id'],binding,m,kind,rows,audit)
                    manifest=assemble(artifact,[m],kind,{m['example_id']:binding},view_identity_sha='held',
                        identity_sha='identity',selection_sha='selection',checkpoint=checkpoint)
                    relative=f'{fold}/{kind}/prediction_manifest.json'
                    report['artifacts'].append({'fold_id':fold,'model':kind,'prediction_manifest':relative,
                        'prediction_manifest_sha256':sha256(root/relative),'prediction_csv_sha256':manifest['prediction_csv_sha256'],
                        'prediction_row_count':1,'available_row_count':1})
                    expected[relative]={'full_manifest':manifest,'known_fields':manifest}
            proof=verify_prediction_files(root,report,expected,metas)
            self.assertEqual(len(proof),10);self.assertEqual(calls,[])
            with self.assertRaises(PermissionError):guard(0)
            (root/'f4/anchor_tcn/predictions.csv').write_text('altered',encoding='utf-8')
            with self.assertRaises(ValueError):verify_prediction_files(root,report,expected,metas)
            self.assertEqual(calls,[])
            with self.assertRaises(ValueError):verify_prediction_files(root,{'artifacts':report['artifacts'][:-1]},expected,metas)

if __name__=='__main__':unittest.main()
