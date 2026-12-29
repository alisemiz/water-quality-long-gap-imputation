"""Create one final Colab upload for portable weights, runtime and honest report/demo."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from station_holdout_pilot_contract_v1 import metadata_train
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from export_project_delivery_v1 import PROTOCOL_REL,preflight
from prepare_project_delivery_v1 import build,DELIVERY_REL
from audit_four_arch_final_archive_v1 import REPORT_REL
from validate_python_global_names_v1 import validate_file

BUNDLE_REL='dist/CEVRE_PRO_delivery_export_v1.pyz'


def bootstrap():
    s=BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from export_project_delivery_v1 import run')
    s=s.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_delivery_export_v1_').replace('pilot_bundle_v1','project_delivery_export_bundle_v1')
    a=s.index("fields=('status'");b=s.index('print(json.dumps',a)
    return s[:a]+"fields=('status','models_included','runtime_parity_checks','model_optimizer_steps','validation_used','final_test_used','portable_model_bundle_completed','delivery_archive','report','results_archive')\n"+s[b:]


def run(root):
    root=Path(root).resolve();build(root);final=read_json(root/REPORT_REL/'report.json');audit=read_json(root/REPORT_REL/'archive_validation.json')
    if sha256(root/REPORT_REL/'report.json')!=audit['report_sha256']:raise ValueError('Verified final report changed')
    reference=read_json(root/'configs/modeling/four_arch_final_evaluation_protocol_v1.json')
    for name,h in reference['payload_dependency_sha256'].items():
        if name.endswith('.py') and sha256(root/name)!=h:raise ValueError('Frozen model/reference implementation changed: '+name)
    # Use the already validated final-runtime allowlist. Historical failed
    # generators remain archived and must not enter the application release.
    code_names={n for n in reference['payload_dependency_sha256'] if n.startswith('src/modeling/') and n.endswith('.py')}
    code_names.update('src/modeling/'+n for n in ('impute_window_v1.py','export_project_delivery_v1.py','build_project_delivery_export_v1.py','prepare_project_delivery_v1.py','audit_four_arch_final_archive_v1.py'))
    code=[root/n for n in sorted(code_names)]
    files={str(p.relative_to(root)).replace('\\','/'):p.read_bytes() for p in code}
    for path in code:validate_file(path)
    template=root/DELIVERY_REL;template_hash={}
    for path in sorted(template.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            name=str(path.relative_to(template)).replace('\\','/')
            if name.startswith('models/') or name=='bundle_manifest.json':raise ValueError('Preview must not contain unverified model weights')
            template_hash[name]=sha256(path);files['delivery_template/'+name]=path.read_bytes()
    base=metadata_train(root);examples=[]
    import hashlib
    for family,duration in [('short',96),('medium',672),('long',1632)]:
        pool=[(i,r) for i,(sid,r) in enumerate(base.examples) if sid=='USGS-01632900' and r['window_family']==family and r['pattern_id']=='full_five_channel_blackout' and r['masked_steps_per_channel']==duration]
        i,r=min(pool,key=lambda pair:hashlib.sha256(('delivery_smoke_v1|2026121401|'+pair[1]['example_id']).encode()).hexdigest());examples.append({**r,'source_dataset_index':i})
    trained=read_json(root/'data/interim/modeling/reports/four_arch_full_training_v1/report.json')
    old=read_json(root/'configs/modeling/four_arch_full_training_protocol_v1.json')
    p={'protocol_id':'project_delivery_export_v1','status':'frozen_delivery_export_and_train_only_parity',
        'payload_dependency_sha256':{n:hashlib.sha256(raw).hexdigest() for n,raw in sorted(files.items())},
        'frozen_root_sha256':old['frozen_dependency_sha256'],'delivery_template_sha256':template_hash,
        'final_report_sha256':audit['report_sha256'],'final_run_name':final['report'].split('/')[-2],
        'training_run_name':trained['report'].split('/')[-2],'environment':trained['environment'],
        'smoke_examples':examples,'parity':'Three metadata-fixed TRAIN full-five windows, one per family, plus synthetic natural-gap CSV. Compare frozen reference predict_case against new application engine,100draw/50step/chunk8; no target API, score or optimizer.',
        'scope':'Copy exact frozen4checkpoint bytes. Preserve benchmark decisions and reported California metrics. Package13frozen runtime dependencies, inference adapter, synthetic usage example, report and offline recorded-result explorer.',
        'natural_adapter_limit':'New application query adapter maps requested natural cells to legacy query plane, preserving source-natural provenance outside model condition. Observed and quality-excluded queries rejected. Original CSV unchanged; model outputs never become source ground truth. No claim of natural-gap accuracy/calibration.',
        'optimizer_steps':0,'validation_used':False,'final_test_inference_permitted':False,'post_test_model_or_weight_refitting':False}
    atomic_json(root/PROTOCOL_REL,p);files[PROTOCOL_REL]=(root/PROTOCOL_REL).read_bytes()
    # Materialize only the developer-owned protocol in the normal root; preview
    # assets retain their workspace paths, so local preflight uses a temp payload.
    manifest={'contract_id':'project_delivery_export_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{n:hashlib.sha256(raw).hexdigest() for n,raw in sorted(files.items())}}
    with zipfile.ZipFile(root/BUNDLE_REL,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,raw in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,12,14,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,raw)
        z.writestr('payload_manifest.json',(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode());z.writestr('__main__.py',bootstrap().encode())
    result={'status':'ready_project_delivery_export_v1_colab_execution_pending','package':BUNDLE_REL,'package_sha256':sha256(root/BUNDLE_REL),
        'package_bytes':(root/BUNDLE_REL).stat().st_size,'payload_file_count':len(files),'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'final_report_sha256':audit['report_sha256'],'models_to_export':4,'mandatory_target_free_parity_checks':4,
        'local_preview':DELIVERY_REL,'local_torch_runtime_available':False,'optimizer_steps_executed_locally':0,'new_final_test_inference':False,
        'portable_weights_export_completed':False}
    atomic_json(root/'dist/project_delivery_export_v1_release.json',result);print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args()
    import sys
    sys.path.insert(0,str(a.root/'data/interim/modeling/local_numeric_runtime_v1'));run(a.root)
