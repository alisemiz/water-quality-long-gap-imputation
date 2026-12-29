"""Final metadata frame, exact decision freeze and post-freeze sealed input staging."""
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from station_holdout_development_v1 import read_json, sha256, digest_json
from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset, resolve_project_path
from four_arch_full_training_contract_v1 import preflight as training_preflight, MODELS
from audit_hybrid_inner_development_archive_v1 import encoded

PROTOCOL_REL = 'configs/modeling/four_arch_final_evaluation_protocol_v1.json'
ARTIFACT_REL = 'data/interim/modeling/four_arch_final_evaluation_v1'
TRAIN_REL = 'data/interim/modeling/reports/four_arch_full_training_v1'
SPLIT_REL = 'data/processed/multistation_v1/manifest.json'
MASK_REL = 'data/processed/masks_multistation_v1/manifest.json'
METHODS = ('interpolation', *MODELS, 'four_weighted_adjusted')
REASON = 'One predeclared bounded California final evaluation of the frozen four-family 20000-step hybrid; no post-test tuning.'


def relative(name): return str(name).replace('\\', '/')


def immutable_bytes(path, raw):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw: raise ValueError('Committed artifact changed: '+str(path))
        return
    tmp = path.with_name(path.name+'.tmp'); tmp.write_bytes(raw); tmp.replace(path)


def immutable_json(path, value): immutable_bytes(path, encoded(value))


def metadata_frame(records, source_sha, mask_sha, *, seed=2026121416, cap=2):
    if len(records) != 46608 or cap != 2 or seed != 2026121416: raise ValueError('Predeclared final frame scope differs')
    groups = defaultdict(list)
    for index, m in enumerate(records):
        if m['station_id'] != 'USGS-11447650' or m['split'] != 'test' or m['source_csv_sha256'] != source_sha: raise ValueError('Final metadata source/role differs')
        groups[m['window_family'], m['pattern_id'], m['masked_steps_per_channel']].append((index,m))
    selected = []; support = []
    for key, pool in sorted(groups.items()):
        def rank(pair): return hashlib.sha256(f'four_arch_final_v1|{seed}|{pair[1]["example_id"]}'.encode()).hexdigest()
        ranked = sorted(pool, key=rank); chosen = []; clusters = set()
        for item in ranked:
            cluster = item[1].get('overlap_cluster_id')
            if not cluster: raise ValueError('Missing final overlap-cluster metadata')
            if cluster not in clusters: chosen.append(item); clusters.add(cluster)
            if len(chosen) == cap: break
        support.append({'window_family':key[0], 'pattern_id':key[1], 'masked_steps_per_channel':key[2],
            'available_masks':len(pool), 'selected_masks':len(chosen), 'selected_distinct_clusters':len(clusters)})
        selected.extend({**m,'source_dataset_index':i} for i,m in chosen)
    selected.sort(key=lambda m:m['example_id'])
    cases = sum(len(m['parameter_codes']) for m in selected)
    cells = sum(m['masked_steps_per_channel']*len(m['parameter_codes']) for m in selected)
    strata = {(m['window_family'],m['pattern_id'],m['masked_steps_per_channel'],c) for m in selected for c in m['parameter_codes']}
    if (len(groups),len(selected),cases,cells,len(strata)) != (63,126,216,102072,108): raise ValueError('Bounded final support differs')
    return {'contract_id':'four_arch_final_metadata_frame_v1', 'station_id':'USGS-11447650', 'source_csv_sha256':source_sha,
        'mask_jsonl_sha256':mask_sha, 'seed':seed, 'per_pattern_duration_cap':cap, 'universe_mask_count':46608,
        'selected_mask_count':126, 'selected_channel_cases':216, 'target_cell_count':102072, 'channel_stratum_count':108,
        'selection':'SHA256 rank within family/pattern/duration; take first two distinct existing overlap-cluster IDs. No numerical targets or predictions.',
        'strata':support, 'examples':selected, 'full_46608_benchmark_completed_claimed':False,
        'numeric_target_views_opened':0, 'confidence_intervals_planned':False}


def preflight(root, payload):
    root, payload = Path(root), Path(payload); p = read_json(payload/PROTOCOL_REL)
    if (p['protocol_id'] != 'four_arch_final_evaluation_v1' or p['status'] != 'frozen_before_final_test_access'
        or p['methods'] != list(METHODS) or p['primary'] != METHODS[-1] or p['optimizer_steps']
        or p['validation_used'] or not p['final_test_access_requires_valid_freeze'] or p['post_test_tuning_permitted']): raise ValueError('Final evaluation scope differs')
    for name,h in p['payload_dependency_sha256'].items():
        if sha256(payload/name) != h: raise ValueError('Final payload changed: '+name)
    train_p, _, batches = training_preflight(root,payload)
    report = read_json(payload/TRAIN_REL/'report.json')
    if sha256(payload/TRAIN_REL/'report.json') != p['training_report_sha256'] or report['status'] != 'completed_four_arch_full_training_v1': raise ValueError('Completed training evidence changed')
    frame = read_json(payload/p['frame'])
    if sha256(payload/p['frame']) != p['frame_sha256'] or frame['selected_mask_count'] != 126 or frame['numeric_target_views_opened']: raise ValueError('Frozen final metadata frame differs')
    if p['sampling'] != {'draws':100,'steps':50,'chunk_size':8,'quantiles':[.05,.25,.5,.75,.95],'quantile_method':'linear'}: raise ValueError('Sampling decision changed')
    if train_p['next_evaluation']['selection_seed'] != frame['seed'] or train_p['next_evaluation']['final_test_metadata_cap_per_pattern_duration'] != 2: raise ValueError('Earlier predeclaration differs')
    return p, train_p, report, batches, frame


def verify_freeze(root, manifest_rel, reason=REASON):
    root = Path(root); f = read_json(resolve_project_path(root,manifest_rel))
    # Reuse the loader's actual validator on metadata only, before staging CSVs.
    context = SimpleNamespace(root=root, split_manifest=read_json(root/SPLIT_REL), mask_manifest=read_json(root/MASK_REL))
    result = MultistationMaskedDataset._validate_final_freeze_manifest(context,
        final_freeze_manifest_rel=manifest_rel, access_reason=reason,
        split_manifest_path=root/SPLIT_REL, mask_manifest_path=root/MASK_REL)
    for a in f['frozen_artifacts'].values():
        if sha256(resolve_project_path(root,a['path'])) != a['sha256']: raise PermissionError('Additional frozen artifact differs')
    if (f['primary'] != METHODS[-1] or f['post_test_tuning_permitted'] or f['optimizer_steps_after_freeze']
        or not f['bounded_subset_only'] or f['selected_mask_count'] != 126): raise PermissionError('Final freeze scope differs')
    return result


def freeze_decisions(root, payload, output, p, trained, source_gate):
    root,payload,output = Path(root),Path(payload),Path(output); protocol_sha = sha256(payload/PROTOCOL_REL)
    project_rel = ARTIFACT_REL+'/freeze_'+protocol_sha[:12]; saved = output/'freeze'; saved.mkdir(parents=True,exist_ok=True)
    # Actual checkpoint bytes, including all four members, become project-local
    # frozen artifacts so the existing final-test loader can validate them.
    if len(trained['records'])!=4 or {r['model'] for r in trained['records']}!=set(MODELS):raise ValueError('Four terminal members required for freeze')
    files={}
    for r in trained['records']:
        raw=Path(r['checkpoint']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r['checkpoint_sha256']:raise ValueError('Checkpoint changed between model loading and freeze copy')
        files[r['model']+'.pt']=raw
    files.update({'model_config.json':encoded({'component_order':list(MODELS),'backbone':p['backbone'],
        'diffusion':p['diffusion'],'new_architecture_settings':p['new_architecture_settings'],'public_coordinates':'absolute_scaled'}),
        'scaler_decision.json':encoded({'selected_candidate':p['scaler_candidate'], 'train_report_sha256':sha256(payload/p['scaler_report']),
            'parameters':read_json(payload/p['scaler_report'])['candidates'][p['scaler_candidate']]['parameters'],
            'parameters_fit_role':'train','parameters_fit_validation_used':False,'parameters_fit_final_test_used':False,
            'selection_provenance':'Robust IQR selected during earlier Florida scaler development; no new final-station tuning.',
            'inverse':'physical = absolute_scaled * train_scale + train_center, once; no value clipping'}),
        'scaler_report.json':(payload/p['scaler_report']).read_bytes(), 'scoring_protocol.json':(payload/PROTOCOL_REL).read_bytes(),
        'training_report.json':(payload/TRAIN_REL/'report.json').read_bytes(), 'fusion_transfer.json':(payload/p['fusion_transfer']).read_bytes(),
        'metadata_frame.json':(payload/p['frame']).read_bytes(), 'source_gate.json':encoded(source_gate),
        'development_report.json':(payload/'data/interim/modeling/reports/four_arch_development_v1/report.json').read_bytes()})
    for name,raw in files.items(): immutable_bytes(saved/name,raw); immutable_bytes(root/project_rel/name,raw)
    names = {'model_checkpoint':'anchor_v.pt', 'model_config':'model_config.json','scaler_decision':'scaler_decision.json','scaler_report':'scaler_report.json',
        'scoring_protocol':'scoring_protocol.json','validation_reports':'development_report.json',
        'training_report':'training_report.json','fusion_rule':'fusion_transfer.json','metadata_frame':'metadata_frame.json','source_gate':'source_gate.json',
        **{'checkpoint_'+kind:kind+'.pt' for kind in MODELS}}
    artifacts = {k:{'path':project_rel+'/'+name,'sha256':sha256(saved/name)} for k,name in names.items()}
    split, masks = read_json(root/SPLIT_REL),read_json(root/MASK_REL)
    path = saved/'final_freeze.json'
    timestamp = read_json(path)['frozen_at_utc'] if path.exists() else datetime.now(timezone.utc).isoformat(timespec='seconds')
    f = {'status':'frozen_for_final_test','contract_id':'four_arch_final_decision_freeze_v1',
        'split_id':split['split_id'],'mask_plan_id':masks['mask_plan_id'], 'split_manifest_sha256':sha256(root/SPLIT_REL),
        'mask_manifest_sha256':sha256(root/MASK_REL),'mask_config_sha256':masks['mask_config_sha256'],
        'final_test_access_reason':REASON,'frozen_at_utc':timestamp,'frozen_artifacts':artifacts,
        'protocol_sha256':protocol_sha,'primary':METHODS[-1],'bounded_subset_only':True,'selected_mask_count':126,
        'post_test_tuning_permitted':False,'optimizer_steps_after_freeze':0}
    immutable_json(path,f); rel=project_rel+'/final_freeze.json'; immutable_bytes(root/rel,path.read_bytes())
    freeze_sha=verify_freeze(root,rel); immutable_json(output/'final_freeze.json',f)
    return rel,freeze_sha


def stage_sealed_inputs(root, payload, p, freeze_rel):
    root,payload=Path(root),Path(payload); freeze_sha=verify_freeze(root,freeze_rel)
    with zipfile.ZipFile(payload/p['sealed_inputs']) as z:
        wanted=p['final_input_sha256']
        if len(z.namelist())!=len(wanted) or set(z.namelist())!=set(wanted) or z.testzip(): raise ValueError('Sealed input allowlist differs')
        for name,h in wanted.items():
            path=resolve_project_path(root,name); raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=h: raise ValueError('Sealed final input bytes changed')
            immutable_bytes(path,raw)
    return {'status':'staged_final_inputs_after_valid_freeze_v1','freeze_sha256':freeze_sha,
        'files':p['final_input_sha256'],'final_test_loader_constructed':False}


class FinalTargets:
    def __init__(self, base, reader, allowed, completion_sha):
        if base.role!='final_test' or not completion_sha or len(completion_sha)!=64: raise PermissionError('Missing final prediction completion')
        self.reader,self.allowed,self.opened=reader,frozenset(allowed),[]
    def __call__(self,index):
        if type(index) is not int or index not in self.allowed: raise PermissionError('Target outside frozen final subset')
        if index in self.opened: raise PermissionError('Final target view requested twice in this process')
        self.opened.append(index);return self.reader(index)
