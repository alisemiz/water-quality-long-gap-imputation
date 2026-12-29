"""Atomic per-mask prediction receipts and target access only after full completion."""
import hashlib
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,digest_json
from station_holdout_prediction_artifacts_v1 import safe_example_id
from four_arch_final_contract_v1 import immutable_json


def sample_seed(example_id):
    return int.from_bytes(hashlib.sha256(f'four_arch_final_sample_v1|2026121416|{example_id}'.encode()).digest()[:8],'big')%2**63


def save_npy(np,path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.save(f,value,allow_pickle=False)
    tmp.replace(path)


def case_binding(meta,identity_sha,freeze_sha,checkpoints):
    return {'run_identity_sha256':identity_sha,'final_freeze_sha256':freeze_sha,'metadata_sha256':digest_json(meta),
        'checkpoint_sha256':{k:v for k,v in checkpoints.items()},'sample_seed':sample_seed(meta['example_id'])}


def verify_case(np,folder,meta,binding):
    folder=Path(folder);mf=read_json(folder/'prediction_manifest.json');count=meta['masked_steps_per_channel']*len(meta['parameter_codes'])
    if mf['contract_id']!='four_arch_final_case_v1' or mf['binding']!=binding or mf['row_count']!=count or mf['target_views_opened'] or mf['coordinates']!='physical_raw':raise ValueError('Final case binding differs')
    arrays={}
    for name,shape,dtype in [('predictions',(count,6,5),'<f8'),('draws',(100,count),'<f8'),('availability',(count,),'|u1')]:
        path=folder/(name+'.npy')
        if sha256(path)!=mf[name+'_sha256']:raise ValueError('Committed final array changed')
        value=np.load(path,allow_pickle=False)
        if value.shape!=shape or value.dtype.str!=dtype or not np.isfinite(value).all():raise ValueError('Final array shape/dtype/finite differs')
        arrays[name]=value
    q=arrays['predictions'];a=arrays['availability']
    if np.any(np.diff(q,axis=2)<0) or not np.all((a==0)|(a==1)):raise ValueError('Invalid final quantile/support')
    expected=np.quantile(arrays['draws'],[.05,.25,.5,.75,.95],axis=0,method='linear').T
    if not np.array_equal(q[:,2,:],expected):raise ValueError('Diffusion quantiles differ from retained physical draws')
    return mf,q,a


def commit_case(np,folder,meta,binding,q,draws,availability,boundaries):
    folder=Path(folder)
    if (folder/'prediction_manifest.json').exists():return verify_case(np,folder,meta,binding)
    for name,value in [('predictions',q),('draws',draws),('availability',availability)]:save_npy(np,folder/(name+'.npy'),value)
    immutable_json(folder/'prediction_manifest.json',{'contract_id':'four_arch_final_case_v1','binding':binding,
        'row_count':len(q),'coordinates':'physical_raw','target_views_opened':0,'visible_boundaries':boundaries,
        **{name+'_sha256':sha256(folder/(name+'.npy')) for name in ('predictions','draws','availability')}})
    return verify_case(np,folder,meta,binding)


def complete(np,output,frame,identity_sha,freeze_sha,checkpoints):
    output=Path(output);artifacts=[];values=[];support=[]
    for i,meta in enumerate(frame['examples']):
        folder=output/'forecasts'/safe_example_id(meta['example_id']);binding=case_binding(meta,identity_sha,freeze_sha,checkpoints)
        mf,q,a=verify_case(np,folder,meta,binding);values.append(q);support.append(a)
        artifacts.append({'example_id':meta['example_id'],'manifest':str((folder/'prediction_manifest.json').relative_to(output)).replace('\\','/'),
            'manifest_sha256':sha256(folder/'prediction_manifest.json'),'row_count':len(q),
            **{name+'_sha256':mf[name+'_sha256'] for name in ('predictions','draws','availability')}})
        if (i+1)%10==0 or i+1==len(frame['examples']):print(f'Verified final prediction/draw receipts: {i+1}/126; target views sealed.',flush=True)
    proof={'contract_id':'four_arch_all_final_forecasts_before_targets_v1','identity_sha256':identity_sha,
        'freeze_sha256':freeze_sha,'frame_sha256':digest_json(frame),'case_count':len(artifacts),
        'row_count':sum(a['row_count'] for a in artifacts),'target_views_opened':0,'artifacts':artifacts}
    if proof['case_count']!=126 or proof['row_count']!=102072:raise ValueError('Incomplete final generation')
    immutable_json(output/'forecasts_completion.json',proof)
    return proof,np.concatenate(values),np.concatenate(support)


def verify_completion_bytes(output,frame,completion):
    output=Path(output)
    if (read_json(output/'forecasts_completion.json')!=completion or completion['contract_id']!='four_arch_all_final_forecasts_before_targets_v1'
        or completion['case_count']!=126 or completion['row_count']!=102072 or completion['target_views_opened']
        or completion['frame_sha256']!=digest_json(frame) or len(completion['artifacts'])!=126):raise PermissionError('Incomplete final prediction proof')
    for i,(meta,a) in enumerate(zip(frame['examples'],completion['artifacts'])):
        wanted='forecasts/'+safe_example_id(meta['example_id'])+'/prediction_manifest.json'
        if a['example_id']!=meta['example_id'] or a['manifest']!=wanted:raise PermissionError('Final completion frame differs')
        path=output/wanted
        if sha256(path)!=a['manifest_sha256']:raise PermissionError('Final manifest changed before targets')
        mf=read_json(path)
        if mf['binding']['final_freeze_sha256']!=completion['freeze_sha256'] or mf['binding']['run_identity_sha256']!=completion['identity_sha256'] or mf['binding']['metadata_sha256']!=digest_json(meta) or mf['target_views_opened']:raise PermissionError('Final completion binding differs')
        for name in ('predictions','draws','availability'):
            if mf[name+'_sha256']!=a[name+'_sha256'] or sha256(path.parent/(name+'.npy'))!=a[name+'_sha256']:raise PermissionError('Final array changed before targets')
        if (i+1)%10==0 or i+1==126:print(f'Final byte gate before target access: {i+1}/126.',flush=True)
