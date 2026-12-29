"""Verify CPU preparation artifacts without opening any synthetic target view."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from hybrid_nested_data_v1 import PROTOCOL_REL,fit3_schedule
from prepare_hybrid_nested_development_v1 import static_preflight
from station_holdout_development_v1 import read_json,sha256,digest_json,atomic_json

REPORT_REL='data/interim/modeling/reports/hybrid_nested_preparation_v1'
def digest(raw):return hashlib.sha256(raw).hexdigest()

def validate(root,source):
    root=Path(root);p,pools,assignments,selections=static_preflight(root,root)
    expected={'report.json','identity.json','protocol.json','nested_manifest.json',
        *(f'selections/{sid}.json' for sid in selections),
        *(f'pools/{pid}/{name}' for pid in pools for name in ('scaler.json','schedule.json','pool_completion.json'))}
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=len(expected) or set(z.namelist())!=expected or any(i.file_size>4_000_000 for i in z.infolist()):
            raise ValueError('Unexpected nested preparation archive members/sizes')
        if z.testzip() is not None:raise ValueError('Nested preparation CRC failed')
        assets={name:z.read(name) for name in expected}
    report=json.loads(assets['report.json']);identity=json.loads(assets['identity.json']);nested=json.loads(assets['nested_manifest.json'])
    release=read_json(root/'dist/hybrid_nested_preparation_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256']:raise ValueError('Preparation package changed')
    with zipfile.ZipFile(root/release['package']) as z:payload_sha=digest(z.read('payload_manifest.json'))
    protocol_sha=sha256(root/PROTOCOL_REL);identity_sha=digest(assets['identity.json'])
    if assets['protocol.json']!=(root/PROTOCOL_REL).read_bytes() or identity['protocol_sha256']!=protocol_sha or identity['payload_manifest_sha256']!=payload_sha or identity['source_identity']!=p['source_identity']:
        raise ValueError('Prepared identity/protocol/source differs')
    fields={'status':'completed_hybrid_nested_preparation_v1','identity_sha256':identity_sha,'protocol_sha256':protocol_sha,
        'unique_fit3_pool_count':10,'nested_assignment_count':20,'new_selection_mask_count':628,
        'unavailable_inner_stratum_count':1,'original_outer_evaluation_mask_count':630,'source_role':'train',
        'source_data_and_masks_modified':False,'optimizer_steps':0,'new_model_training_started':False,
        'synthetic_target_views_opened':0,'hybrid_weights_fitted':False,'validation_used':False,'final_test_used':False}
    if any(report.get(k)!=v for k,v in fields.items()):raise ValueError('Preparation report gate differs')
    if len(report['output_artifacts'])!=38 or {a['path'] for a in report['output_artifacts']}!=expected-{'report.json'}:
        raise ValueError('Preparation output artifact allowlist differs')
    if any(digest(assets[a['path']])!=a['sha256'] for a in report['output_artifacts']):raise ValueError('Preparation artifact hash differs')
    if nested['nested_assignments']!=assignments or nested['source_identity']!=p['source_identity'] or nested['preparation_identity_sha256']!=identity_sha or nested['outer_evaluation_references']!=p['outer_evaluation_references']:
        raise ValueError('Prepared nested partitions/lineage differ')
    for sid,s in selections.items():
        if json.loads(assets[f'selections/{sid}.json'])!=s:raise ValueError('Prepared selection metadata differs')
    split=read_json(root/'data/processed/multistation_v1/manifest.json')
    counts={e['station_id']:e['target_eligible_counts_by_parameter'] for e in split['stations'] if e['role']=='train'}
    records=[]
    for number,(pid,view) in enumerate(sorted(pools.items())):
        folder=f'pools/{pid}/';marker=json.loads(assets[folder+'pool_completion.json'])
        scaler=json.loads(assets[folder+'scaler.json']);schedule=json.loads(assets[folder+'schedule.json'])
        wanted={'contract_id':'hybrid_fit3_preparation_pool_v1','preparation_identity_sha256':identity_sha,
            'protocol_sha256':protocol_sha,'pool_id':pid,'fit_view_identity_sha256':view.identity_sha256,
            'fit_station_ids':list(view.station_ids),'excluded_station_ids':sorted(set(counts)-set(view.station_ids)),
            'scaler_sha256':digest(assets[folder+'scaler.json']),'schedule_sha256':digest(assets[folder+'schedule.json']),
            'model_training_performed':False,'synthetic_target_views_opened':0}
        if marker!=wanted or scaler['fit_view_identity']!=view.identity() or scaler['fit_view_identity_sha256']!=view.identity_sha256:
            raise ValueError('Prepared pool/scaler lineage differs')
        if schedule!=fit3_schedule(view,steps=2000,batch_size=2,seed=20261210+number):raise ValueError('Prepared deterministic schedule differs')
        for code,param in scaler['parameters'].items():
            s=scaler['pooled_fit_statistics'][code]
            if scaler['eligible_fit_counts_by_channel_station'][code]!={sid:counts[sid][code] for sid in view.station_ids} or s['n']!=sum(counts[sid][code] for sid in view.station_ids):
                raise ValueError('Prepared scaler counts differ from frozen CSV manifest')
            if param!={'transform':'identity','center':s['median'],'scale':s['iqr']} or not s['iqr']>0 or s['q3']-s['q1']!=s['iqr']:
                raise ValueError('Prepared scaler affine parameters differ')
        records.append(marker)
    if records!=report['pool_records'] or records!=nested['pool_records']:raise ValueError('Prepared pool records differ')
    validation={'status':'passed_hybrid_nested_preparation_archive_v1','source_zip_sha256':sha256(source),
        'report_sha256':digest(assets['report.json']),'protocol_sha256':protocol_sha,'artifact_hashes_verified':38,
        'scaler_fit_count_manifest_checks':50,'candidate_schedule_batches_reconstructed':20000,
        'unique_fit3_pool_count':10,'nested_assignment_count':20,'new_selection_mask_count':628,
        'synthetic_target_views_opened_by_auditor':0,'optimizer_steps':0,'validation_used':False,'final_test_used':False}
    return assets,validation

def archive(root,source):
    assets,validation=validate(root,source);folder=Path(root)/REPORT_REL
    for name,raw in assets.items():
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing prepared artifact differs: '+name)
        path.write_bytes(raw)
    (folder/'results.zip').write_bytes(Path(source).read_bytes());atomic_json(folder/'archive_validation.json',validation)
    return validation

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args()
    print(json.dumps(archive(a.root,a.archive),indent=2))
