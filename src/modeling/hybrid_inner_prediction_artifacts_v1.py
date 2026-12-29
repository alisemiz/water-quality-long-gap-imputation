"""Station-disjoint inputs and resumable physical CSV / float32 draw artifacts."""
import ast,copy,csv,hashlib,math,shutil,struct
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json,digest_json
from station_holdout_prediction_artifacts_v1 import (
    QUANTILES,header as old_header,verify_csv as old_verify_csv,target_layout,safe_example_id)
from hybrid_inner_components_contract_v1 import MODELS,PREP_REL

PROTOCOL_REL='configs/modeling/hybrid_inner_predictions_protocol_v1.json'
TRAIN_REPORT_REL='data/interim/modeling/reports/hybrid_inner_components_training_v1'

def alias(kind):
    if kind not in (*MODELS,'interpolation'):raise ValueError('Unknown inner prediction kind')
    return 'v' if kind.endswith('_v') else 'interpolation' if kind=='interpolation' else 'deterministic_tcn'
def verify_csv(path,metas,kind):return old_verify_csv(path,metas,alias(kind))
def sample_seed(pool_id,example_id):
    return int.from_bytes(hashlib.sha256(f'hybrid_inner_draws_v1|20261210|{pool_id}|{example_id}'.encode()).digest()[:8],'big')%2**63

def station_metas(base,selection):
    if base.role!='train' or selection['source_role']!='train' or selection['selection_uses_numeric_targets']:
        raise PermissionError('Inner predictions require frozen TRAIN metadata')
    metas=[]
    for selected in selection['examples']:
        index=selected['source_dataset_index'];sid,record=base.examples[index]
        if sid!=selection['station_id'] or sid!=selected['station_id'] or any(record[k]!=v for k,v in selected.items() if k not in ('station_id','source_dataset_index')):
            raise ValueError('Inner selected mask/source metadata differs')
        metas.append({**copy.deepcopy(record),'station_id':sid,'source_dataset_index':index,'hybrid_role':'inner_oof_visible_inputs'})
    if len(metas)!=selection['example_count'] or [m['example_id'] for m in metas]!=sorted({m['example_id'] for m in metas}):raise ValueError('Inner selection IDs/count differ')
    return metas

class InnerOOFView:
    role='hybrid_inner_oof'
    def __init__(self,base,fit,assignment,selection,selection_sha):
        self.base,self.fit,self.assignment,self.selection_sha=base,fit,assignment,selection_sha
        if fit.base is not base or list(fit.station_ids)!=assignment['fit_station_ids'] or assignment['inner_heldout_station_id'] in fit.station_ids or assignment['outer_heldout_station_id'] in fit.station_ids or assignment['inner_heldout_station_id']==assignment['outer_heldout_station_id'] or selection['station_id']!=assignment['inner_heldout_station_id']:
            raise PermissionError('Both heldout stations must be excluded from FIT3')
        self.metas=station_metas(base,selection)
    def identity(self):
        return {'contract_id':'hybrid_inner_oof_visible_view_v1','role':self.role,'assignment':self.assignment,
            'fit_view_identity_sha256':self.fit.identity_sha256,'selection_sha256':self.selection_sha,
            'heldout_source_csv_sha256':self.base.stations[self.assignment['inner_heldout_station_id']].source_csv_sha256,
            'example_count':len(self.metas)}
    def metadata_at(self,index):
        if type(index) is not int or not 0<=index<len(self.metas):raise IndexError('Inner OOF index outside selection')
        m=self.metas[index]
        if m['station_id']!=self.assignment['inner_heldout_station_id'] or m['station_id'] in self.fit.station_ids:raise PermissionError('Inner OOF station crossing')
        return copy.deepcopy(m)
    def model_inputs_at(self,index):return self.base.model_inputs_at(self.metadata_at(index)['source_dataset_index'])
    def __getitem__(self,index):raise PermissionError('Inner OOF full examples/targets sealed during generation')
    def loss_targets_at(self,index):raise PermissionError('Inner OOF targets sealed during generation')

def contexts(base,pools,training,payload):
    payload=Path(payload);result=[]
    for a in training['nested_assignments']:
        path=payload/PREP_REL/f'selections/{a["inner_heldout_station_id"]}.json'
        result.append(InnerOOFView(base,pools[a['pool_id']],a,read_json(path),sha256(path)))
    if len(result)!=20 or sum(len(v.metas) for v in result)!=2512:raise ValueError('Expected twenty inner assignments / 2512 model-input cases')
    return result

def case_binding(identity_sha,view,kind,meta,checkpoint,scaler_sha):
    return {'generation_identity_sha256':identity_sha,'inner_view_identity_sha256':digest_json(view.identity()),
        'assignment':view.assignment,'model':kind,'example_id':safe_example_id(meta['example_id']),
        'example_metadata_sha256':digest_json(meta),'checkpoint_sha256':checkpoint['checkpoint_sha256'],
        'model_state_sha256':checkpoint['model_state_sha256'],'scaler_report_sha256':scaler_sha,
        'sampling_seed':sample_seed(view.fit.pool_id,meta['example_id']) if kind.endswith('_v') else None}

def baseline_binding(identity_sha,meta,selection_sha):
    return {'generation_identity_sha256':identity_sha,'model':'interpolation','example_id':safe_example_id(meta['example_id']),
        'example_metadata_sha256':digest_json(meta),'station_selection_sha256':selection_sha,
        'checkpoint_sha256':None,'scaler_report_sha256':None,'sampling_seed':None}

def verify_draw_file(path,cell_count):
    """Bounded stdlib NPY header/length check. Payload SHA seals original finite draws."""
    path=Path(path)
    with path.open('rb') as handle:
        if handle.read(6)!=b'\x93NUMPY':raise ValueError('Not an NPY draw artifact')
        version=handle.read(2)
        if version==b'\x01\x00':length=struct.unpack('<H',handle.read(2))[0]
        elif version==b'\x02\x00':length=struct.unpack('<I',handle.read(4))[0]
        else:raise ValueError('Unsupported draw NPY version')
        if not 0<length<=8192:raise ValueError('Unsafe draw header length')
        h=ast.literal_eval(handle.read(length).decode('latin1'));offset=handle.tell()
    if h!={'descr':'<f4','fortran_order':False,'shape':(100,cell_count)} or path.stat().st_size!=offset+100*cell_count*4:
        raise ValueError('Draw dtype/shape/byte length differs')
    return {'dtype':'<f4','shape':[100,cell_count],'coordinates':'absolute_model_scaled','sha256':sha256(path)}

def verify_case(folder,binding,meta,kind):
    folder=Path(folder);path=folder/'complete.json'
    if not path.exists():return None
    marker=read_json(path)
    if marker.get('status')!='completed_hybrid_inner_target_free_case_v1' or marker.get('binding')!=binding or marker.get('heldout_targets_accessed') is not False:
        raise ValueError('Inner case binding/target gate differs')
    if sha256(folder/'predictions.csv')!=marker['prediction_csv_sha256'] or verify_csv(folder/'predictions.csv',[meta],kind)!=marker['csv_checks']:
        raise ValueError('Inner case CSV bytes/support differ')
    if kind.endswith('_v'):
        if verify_draw_file(folder/'draws.npy',len(target_layout(meta)))!=marker.get('draws'):raise ValueError('Inner retained draws changed')
    elif marker.get('draws') is not None:raise ValueError('Point/interpolation case must not contain fabricated draws')
    return marker

def write_case(folder,binding,meta,kind,rows,details,*,draws=None,np=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():raise ValueError('Do not overwrite a committed inner case')
    temporary=folder/'predictions.csv.tmp'
    with temporary.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n');writer.writerow(old_header(alias(kind)));writer.writerows(rows)
    checks=verify_csv(temporary,[meta],kind);retained=None
    if kind.endswith('_v'):
        if np is None or draws is None or draws.dtype.str!='<f4' or tuple(draws.shape)!=(100,len(target_layout(meta))) or not np.isfinite(draws).all():raise ValueError('Invalid exact float32 public-model draws')
        path=folder/'draws.npy.tmp'
        with path.open('wb') as handle:np.save(handle,draws,allow_pickle=False)
        retained=verify_draw_file(path,len(target_layout(meta)));path.replace(folder/'draws.npy')
    elif draws is not None:raise ValueError('No synthetic distribution for point/interpolation')
    temporary.replace(folder/'predictions.csv')
    marker={'status':'completed_hybrid_inner_target_free_case_v1','binding':binding,'prediction_csv_sha256':sha256(folder/'predictions.csv'),
        'csv_checks':checks,'draws':retained,'details':details,'heldout_targets_accessed':False}
    atomic_json(folder/'complete.json',marker);return marker

def assemble(folder,metas,kind,bindings,group_binding):
    folder=Path(folder);temporary=folder/'predictions.csv.tmp';cases=[]
    with temporary.open('wb') as handle:
        for i,meta in enumerate(metas):
            case=folder/'cases'/safe_example_id(meta['example_id']);marker=verify_case(case,bindings[meta['example_id']],meta,kind)
            if marker is None:raise ValueError('Cannot assemble missing inner predictions')
            with (case/'predictions.csv').open('rb') as source:
                header=source.readline()
                if i==0:handle.write(header)
                shutil.copyfileobj(source,handle)
            cases.append({'example_id':meta['example_id'],'marker_sha256':sha256(case/'complete.json'),
                'prediction_csv_sha256':marker['prediction_csv_sha256'],'draws':marker['draws']})
    checks=verify_csv(temporary,metas,kind);temporary.replace(folder/'predictions.csv')
    manifest={'contract_id':'hybrid_inner_target_free_group_v1','binding':group_binding,'model':kind,
        'example_count':len(metas),'csv_checks':checks,'prediction_csv_sha256':sha256(folder/'predictions.csv'),
        'case_records':cases,'heldout_targets_accessed':False}
    path=folder/'prediction_manifest.json'
    if path.exists() and read_json(path)!=manifest:raise ValueError('Completed inner prediction group changed')
    if not path.exists():atomic_json(path,manifest)
    return manifest
