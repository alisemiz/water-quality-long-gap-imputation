"""Verify a completed FIT3 report; actual checkpoint bytes stay on Drive."""
import argparse,ast,csv,hashlib,json,math,re,zipfile
from collections import Counter
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from station_holdout_pilot_contract_v1 import metadata_train
from hybrid_inner_components_contract_v1 import PROTOCOL_REL,MODELS,boundary_prefix
from hybrid_nested_data_v1 import nested_pools,PLAN_REL
from multistation_dataset import CHANNEL_CODES,parse_utc

REPORT_REL='data/interim/modeling/reports/hybrid_inner_components_training_v1'
def identity_bytes(value):return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()

def build_eligibility_audit(root):
    """Read only timestamps and eligible flags; never convert numeric target fields."""
    root=Path(root);p=read_json(root/PROTOCOL_REL);base=metadata_train(root)
    manifest=read_json(root/'data/processed/multistation_v1/manifest.json');sources={};counts={}
    for entry in manifest['stations']:
        if entry['role']!='train':continue
        sid=entry['station_id'];path=root/entry['output_csv'].replace(chr(92),'/')
        if sha256(path)!=entry['output_sha256']:raise ValueError('TRAIN CSV changed before eligible-flag audit')
        flags=[bytearray() for code in CHANNEL_CODES];start=None;n=0
        with path.open(encoding='utf-8',newline='') as handle:
            reader=csv.reader(handle);header=next(reader);indices=[header.index(code+'_target_mask') for code in CHANNEL_CODES]
            for row in reader:
                if start is None:start=parse_utc(row[0])
                for c,index in enumerate(indices):
                    if row[index] not in ('0','1'):raise ValueError('Nonbinary eligible flag')
                    flags[c].append(int(row[index]))
                n+=1
        found={code:sum(flags[c]) for c,code in enumerate(CHANNEL_CODES)}
        if n!=entry['row_count'] or found!=entry['target_eligible_counts_by_parameter'] or sha256(path)!=entry['output_sha256']:
            raise ValueError('Eligible-flag count/CSV changed')
        station=base.stations[sid];station.eligible_by_channel=tuple(flags);station.grid_start_utc=start
        sources[sid]={'path':entry['output_csv'].replace(chr(92),'/'),'sha256':entry['output_sha256'],'row_count':n};counts[sid]=found
    pools,assignments=nested_pools(base,read_json(root/PLAN_REL),p['source_identity']);totals={}
    for entry in p['pools']:
        schedule=read_json(root/entry['schedule'])['batches']
        totals[entry['pool_id']]=boundary_prefix(pools[entry['pool_id']],schedule)[-1]
    audit={'contract_id':'hybrid_inner_training_eligibility_audit_v1','source_identity':p['source_identity'],
        'training_protocol_sha256':sha256(root/PROTOCOL_REL),'source_train_csv':sources,'eligible_counts_by_station':counts,
        'pool_boundary_totals':totals,'schedule_sha256_by_pool':{e['pool_id']:e['schedule_sha256'] for e in p['pools']},
        'numeric_target_fields_parsed':False,'synthetic_target_views_opened':0,'optimizer_steps':0,'validation_used':False,'final_test_used':False}
    atomic_json(root/REPORT_REL/'eligibility_audit.json',audit);return audit

def validate(root,source):
    root,source=Path(root).resolve(),Path(source);report=read_json(source);p=read_json(root/PROTOCOL_REL)
    release=read_json(root/'dist/hybrid_inner_components_v1_release.json');protocol_sha=sha256(root/PROTOCOL_REL)
    if protocol_sha!=release['protocol_sha256'] or sha256(root/release['package'])!=release['package_sha256']:raise ValueError('Training release differs')
    with zipfile.ZipFile(root/release['package']) as z:
        raw=z.read('payload_manifest.json');manifest=json.loads(raw)
        for name,expected in manifest['file_sha256'].items():
            if sha256(root/name)!=expected or hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('Frozen training payload differs: '+name)
    for name,expected in p['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Frozen original source changed: '+name)
    env=report['environment']
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['torch'].split('+')[0]!='2.11.0' or env['gpu_name']!='Tesla T4':raise ValueError('Training environment differs')
    identity={'contract_id':'hybrid_inner_components_training_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':hashlib.sha256(raw).hexdigest(),'environment':env}
    identity_sha=hashlib.sha256(identity_bytes(identity)).hexdigest()
    gates={'status':'completed_hybrid_inner_components_training_v1','protocol_sha256':protocol_sha,'identity_sha256':identity_sha,
        'unique_fit3_pool_count':10,'nested_assignment_count':20,'completed_model_count':40,'optimizer_steps_per_model_per_pool':2000,
        'total_retained_optimizer_steps':80000,'old_checkpoint_loaded':False,'excluded_station_targets_accessed':False,
        'heldout_inference_performed':False,'hybrid_weights_fitted':False,'calibration_fitted':False,'candidate_quality_evaluated':False,
        'final_model_selected':False,'validation_used':False,'final_test_used':False}
    for k,v in gates.items():
        if report.get(k)!=v:raise ValueError('Training report gate differs: '+k)
    tree=ast.parse((root/'src/modeling/interpolation_anchor_runtime_checks_v1.py').read_text(encoding='utf-8'))
    checks=[n.args[0].value for n in sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ok'),key=lambda n:n.lineno)]
    anchor={'status':'passed_interpolation_anchor_runtime_contracts_v1','checks':checks,'synthetic_cases_only':True,
        'real_data_optimizer_steps':0,'synthetic_model_optimizer_steps':0,'device':'cuda:0','torch':env['torch'],'validation_used':False,'final_test_used':False}
    runtime={'status':'passed_hybrid_inner_components_runtime_v1','anchor_contracts':anchor,'all_four_factory_backward_paths_checked':True,
        'paired_initialization_checked':True,'checkpoint_resume_codec_passed':True,'synthetic_cpu_codec_optimizer_steps':3,'real_data_optimizer_steps':0,'synthetic_cases_only':True}
    if report['runtime_contracts']!=runtime or len(checks)!=9:raise ValueError('Mandatory training runtime checks differ')
    run_name='hybrid_inner_components_v1_'+protocol_sha[:12];run_path='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/'+run_name
    if report['report']!=run_path+'/report.json':raise ValueError('Training run path differs')
    records=report['records'];lookup={(r['pool_id'],r['model']):r for r in records}
    if len(records)!=40 or set(lookup)!={(e['pool_id'],kind) for e in p['pools'] for kind in MODELS}:raise ValueError('Need forty distinct pool/model records')
    for entry in p['pools']:
        schedule=read_json(root/entry['schedule'])['batches'];counts=dict(Counter(e['station_id'] for b in schedule for e in b['examples']))
        for kind in MODELS:
            item=lookup[entry['pool_id'],kind]
            required={'status':'completed_fixed_fit3_budget_only','step':2000,'seen_station_counts':counts,
                'excluded_station_target_views_opened':0,'checkpoint':f'{run_path}/{entry["pool_id"]}/{kind}/checkpoint_0002000.pt'}
            if any(item.get(k)!=v for k,v in required.items()):raise ValueError('Terminal station/step/path gate differs')
            if type(item['resumed_from_step']) is not int or not 0<=item['resumed_from_step']<=2000:raise ValueError('Invalid resume step')
            if any(not re.fullmatch('[0-9a-f]{64}',item[k]) for k in ('checkpoint_sha256','initial_state_sha256','model_state_sha256')):raise ValueError('Invalid model/checkpoint hash')
            if item['initial_state_sha256']==item['model_state_sha256'] or not math.isfinite(item['elapsed_training_seconds']) or item['elapsed_training_seconds']<=0:raise ValueError('Invalid trained state/time')
            if len(item['first_step_measurements'])!=3:raise ValueError('Missing first-three measurements')
            for i,m in enumerate(item['first_step_measurements']):
                if m['step']!=i+1 or m['family']!=schedule[i]['window_family'] or not 0<m['peak_allocated_bytes']<=p['training']['technical_stop_peak_allocated_bytes'] or m['optimizer_state_tensor_bytes']<=0 or not math.isfinite(m['optimizer_inclusive_compute_seconds']) or m['optimizer_inclusive_compute_seconds']<=0:raise ValueError('Optimizer measurement differs')
            trace=item['loss_trace']
            if [t['step'] for t in trace]!=list(range(100,2001,100)):raise ValueError('Loss trace budget differs')
            for t in trace:
                values=t['native_training_loss_by_family'];family_counts=Counter(b['window_family'] for b in schedule[t['step']-100:t['step']])
                if set(values)!=set(('short','medium','long')) or t['losses_across_objectives_comparable'] is not False or not all(math.isfinite(v) and v>=0 for v in (t['mean_native_training_loss'],*values.values())):raise ValueError('Invalid loss/objective trace')
                if not math.isclose(sum(values[f]*n for f,n in family_counts.items())/100,t['mean_native_training_loss'],rel_tol=1e-10,abs_tol=1e-10):raise ValueError('Loss family means do not reconstruct')
        for a,b in (('anchor_v','absolute_v'),('anchor_tcn','absolute_tcn')):
            if lookup[entry['pool_id'],a]['initial_state_sha256']!=lookup[entry['pool_id'],b]['initial_state_sha256']:raise ValueError('Paired fresh initial states differ')
    path=root/REPORT_REL/'eligibility_audit.json'
    if not path.exists():raise ValueError('Build the TRAIN-only eligible-flag audit first')
    audit=read_json(path)
    if audit['source_identity']!=p['source_identity'] or audit['training_protocol_sha256']!=protocol_sha or audit['schedule_sha256_by_pool']!={e['pool_id']:e['schedule_sha256'] for e in p['pools']} or audit['numeric_target_fields_parsed'] or audit['synthetic_target_views_opened'] or audit['validation_used'] or audit['final_test_used']:raise ValueError('Eligibility audit scope differs')
    for info in audit['source_train_csv'].values():
        if sha256(root/info['path'])!=info['sha256']:raise ValueError('Audited TRAIN source changed')
    for item in records:
        if item['visible_boundary_usage']!=audit['pool_boundary_totals'][item['pool_id']]:raise ValueError('Visible boundary counts differ from eligible CSV flags')
    validation={'status':'passed_hybrid_inner_components_training_report_v1','report_sha256':sha256(source),
        'reconstructed_identity_sha256':identity_sha,'protocol_sha256':protocol_sha,'training_run_name':run_name,
        'eligibility_audit_sha256':sha256(path),'record_count':40,'retained_optimizer_steps':80000,
        'fresh_paired_initial_state_pairs_verified':20,'all_station_exposures_match_fixed_fit3_schedules':True,
        'all_visible_boundaries_match_csv_eligible_flags':True,'all_logged_losses_finite_and_reconstructed':True,
        'summed_recorded_training_seconds':sum(r['elapsed_training_seconds'] for r in records),
        'max_first_three_step_allocated_mib':max(m['peak_allocated_bytes'] for r in records for m in r['first_step_measurements'])/2**20,
        'terminal_checkpoint_bytes_verified_locally':False,'terminal_checkpoint_byte_checks_required_in_generation':40,
        'mandatory_gpu_runtime_contracts_reported_passed':True,'candidate_quality_evaluated':False,
        'new_optimizer_steps':0,'synthetic_target_views_opened_locally':0,'validation_used':False,'final_test_used':False}
    return identity,validation

def ingest(root,source):
    root=Path(root)
    if not (root/REPORT_REL/'eligibility_audit.json').exists():build_eligibility_audit(root)
    identity,validation=validate(root,source);folder=root/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'report.json').exists() and sha256(folder/'report.json')!=sha256(source):raise ValueError('Different completed training report already archived')
    (folder/'report.json').write_bytes(Path(source).read_bytes());(folder/'identity.json').write_bytes(identity_bytes(identity))
    atomic_json(folder/'validation.json',validation);return validation

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args()
    print(json.dumps(ingest(a.root,a.report),indent=2))
