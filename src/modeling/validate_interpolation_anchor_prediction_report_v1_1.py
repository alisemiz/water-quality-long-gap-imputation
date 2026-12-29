"""Verify/archive R5 lineage; actual CSV/checkpoint bytes require the Drive gate."""
from __future__ import annotations
import argparse,hashlib,json,re,zipfile
from pathlib import Path
from station_holdout_development_v1 import PLAN_REL,DevelopmentView,FoldSpec,atomic_json,read_json,sha256
from station_holdout_pilot_contract_v1 import metadata_train
from interpolation_anchor_pilot_contract_v1 import PROTOCOL_REL as PILOT_REL,MODELS,MODEL_IDS
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from interpolation_anchor_prediction_artifacts_v1_1 import PROTOCOL_REL,QUANTILES

REPORT_REL='data/interim/modeling/reports/interpolation_anchor_predictions_v1_1'

def encoded(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')

def validate(root,source):
    root=Path(root).resolve();report=read_json(source)
    generation=read_json(root/PROTOCOL_REL);pilot=read_json(root/PILOT_REL)
    release=read_json(root/'dist/interpolation_anchor_predictions_v1_1_release.json')
    if sha256(root/release['package'])!=release['package_sha256'] or sha256(root/PROTOCOL_REL)!=release['generation_protocol_sha256']:
        raise ValueError('Prediction release changed')
    with zipfile.ZipFile(root/release['package']) as archive:
        raw=archive.read('payload_manifest.json');manifest=json.loads(raw)
        for name,expected in manifest['file_sha256'].items():
            if sha256(root/name)!=expected or hashlib.sha256(archive.read(name)).hexdigest()!=expected:raise ValueError('Prediction payload changed: '+name)
    for name,expected in pilot['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Frozen source changed: '+name)
    identity={'contract_id':'interpolation_anchor_prediction_run_v1_1','generation_protocol_sha256':sha256(root/PROTOCOL_REL),
        'payload_manifest_sha256':hashlib.sha256(raw).hexdigest(),'training_report_sha256':generation['training_report_sha256'],
        'training_identity_sha256':generation['training_identity_sha256'],'environment':report['environment'],
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256}
    identity_sha=hashlib.sha256(encoded(identity)).hexdigest()
    expected={'status':'completed_interpolation_anchor_target_free_predictions_v1_1','identity_sha256':identity_sha,
        'generation_protocol_sha256':sha256(root/PROTOCOL_REL),'training_report_sha256':generation['training_report_sha256'],
        'terminal_checkpoint_bytes_verified':10,'selected_example_count':630,'learned_prediction_case_count':1260,
        'interpolation_case_count':0,'retained_diffusion_draw_count':63000,'learned_prediction_row_count':1020720,
        'optimizer_steps':0,'model_weights_updated':False,'raw_draws_saved':False,'heldout_targets_accessed':False,
        'conversion_smoke_passed':True,'validation_used':False,'final_test_used':False,'candidate_quality_evaluated':False,'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'old_absolute_or_interpolation_predictions_regenerated':False,'resumed_interpolation_case_count':0}
    for key,value in expected.items():
        if report.get(key)!=value:raise ValueError('Completed prediction report gate differs: '+key)
    env=report['environment']
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['torch'].split('+')[0]!='2.11.0' or env['gpu_name']!='Tesla T4':raise ValueError('Prediction environment differs')
    run_name='interpolation_anchor_predictions_v1_1_'+sha256(root/PROTOCOL_REL)[:12]
    if report['report']!='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/'+run_name+'/report.json':raise ValueError('Prediction run path differs')
    artifacts=report['artifacts']
    if len(artifacts)!=10 or len({(a['fold_id'],a['model']) for a in artifacts})!=10:raise ValueError('Need all ten prediction artifacts')
    base=metadata_train(root);training=read_json(root/generation['training_report'])
    expected_manifests={}
    for fold in pilot['folds']:
        spec=FoldSpec.from_plan(root,base,fold['fold_id'])
        held=DevelopmentView(base,spec,'heldout')
        selected=read_json(root/fold['evaluation_selection'])['examples']
        row_count=sum(m['masked_steps_per_channel']*len(m['parameter_codes']) for m in selected)
        channel_pairs=sum(len(m['parameter_codes']) for m in selected)
        for kind in MODELS:
            matches=[a for a in artifacts if (a['fold_id'],a['model'])==(spec.fold_id,kind)]
            if len(matches)!=1:raise ValueError('Missing artifact')
            item=matches[0];learned=kind!='interpolation'
            if item['prediction_manifest']!=f'{spec.fold_id}/{kind}/prediction_manifest.json' or item['prediction_row_count']!=row_count or item['example_count']!=len(selected):raise ValueError('Artifact path/count differs')
            for key in ('prediction_manifest_sha256','prediction_csv_sha256'):
                if not re.fullmatch('[0-9a-f]{64}',item[key]):raise ValueError('Invalid artifact SHA')
            if not 0<=item['resumed_case_count']<=len(selected) or item['fresh_case_count']+item['resumed_case_count']!=len(selected):raise ValueError('Invalid case completion count')
            if not 0<=item['available_row_count']<=row_count or (learned and item['available_row_count']!=row_count):raise ValueError('Invalid availability count')
            checkpoint=next((r for r in training['records'] if r['fold_id']==spec.fold_id and r['model']==kind),{})
            fields={'contract_id':'station_holdout_target_free_predictions_v1' if learned else 'station_holdout_target_free_interpolation_v1',
                'status':'completed_target_free_predictions','view_identity_sha256':held.identity_sha256,
                'generation_identity_sha256':identity_sha,'example_ids':[m['example_id'] for m in selected],
                'prediction_csv':'predictions.csv','prediction_csv_sha256':item['prediction_csv_sha256'],
                'prediction_columns':list(QUANTILES) if kind=='anchor_v' else ['prediction'] if learned else ['prediction','available'],
                'prediction_row_count':row_count,
                'csv_checks':{'row_count':row_count,'available_row_count':item['available_row_count'],
                    'available_example_channel_count':None if learned else channel_pairs if item['available_row_count']==row_count else 0,
                    'unavailable_example_channel_count':None if learned else 0 if item['available_row_count']==row_count else channel_pairs},
                'selection_sha256':fold['evaluation_selection_sha256'],'checkpoint_sha256':checkpoint.get('checkpoint_sha256'),
                'model_state_sha256':checkpoint.get('model_state_sha256'),'heldout_targets_accessed':False}
            fields.update({'model':kind,'semantic_model_id':MODEL_IDS[kind],
                'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'csv_prediction_coordinates':'physical_absolute',
                'public_model_anchor_added_once':True})
            fully_reconstructible=True
            if fully_reconstructible and hashlib.sha256(encoded(fields)).hexdigest()!=item['prediction_manifest_sha256']:raise ValueError('Reconstructed artifact manifest hash differs')
            expected_manifests[item['prediction_manifest']]={'known_fields':{k:v for k,v in fields.items() if k!='csv_checks'},
                'full_manifest':fields if fully_reconstructible else None}
    completion={'contract_id':'interpolation_anchor_all_predictions_v1_1','status':'completed_all_target_free_predictions',
        'identity_sha256':identity_sha,'training_report_sha256':generation['training_report_sha256'],'terminal_checkpoint_byte_checks':10,
        'artifacts':[{k:v for k,v in a.items() if k not in ('fresh_case_count','resumed_case_count')} for a in artifacts],'heldout_targets_accessed':False}
    completion_sha=hashlib.sha256(encoded(completion)).hexdigest()
    if completion_sha!=report['completion_manifest_sha256']:raise ValueError('Reconstructed global completion hash differs')
    if report['resumed_learned_case_count']!=sum(a['resumed_case_count'] for a in artifacts):raise ValueError('Global resume count differs')
    result={'status':'passed_completed_interpolation_anchor_prediction_report_v1_1','report_sha256':sha256(source),
        'reconstructed_identity_sha256':identity_sha,'reconstructed_completion_sha256':completion_sha,
        'generation_protocol_sha256':sha256(root/PROTOCOL_REL),'prediction_run_name':run_name,
        'artifact_count':10,'fully_reconstructed_manifest_count':sum(x['full_manifest'] is not None for x in expected_manifests.values()),
        'selected_example_count':630,'learned_prediction_row_count':1020720,
        'reported_interpolation_available_rows':sum(a['available_row_count'] for a in artifacts if a['model']=='interpolation'),
        'actual_prediction_csv_bytes_verified_locally':False,'actual_checkpoint_bytes_verified_locally':False,
        'optimizer_steps':0,'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False}
    return identity,completion,expected_manifests,result

def ingest(root,source):
    identity,completion,manifests,result=validate(root,source)
    folder=Path(root)/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    target=folder/'report.json'
    if target.exists() and sha256(target)!=result['report_sha256']:raise ValueError('Another prediction report is already archived')
    target.write_bytes(Path(source).read_bytes())
    (folder/'identity.json').write_bytes(encoded(identity));(folder/'completion.json').write_bytes(encoded(completion))
    atomic_json(folder/'expected_manifests.json',manifests);atomic_json(folder/'report_validation.json',result)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);args=parser.parse_args()
    print(json.dumps(ingest(args.root,args.report),indent=2))
