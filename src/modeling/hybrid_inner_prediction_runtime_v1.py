"""Mandatory target-free physical/draw persistence checks before real inputs."""
import array,math,tempfile
from pathlib import Path

def runtime_checks(torch,np):
    from run_residual_anchor_train_diagnostic_v1 import runtime_checks as real_checks
    from generate_hybrid_inner_predictions_v1 import predict_case
    from hybrid_inner_prediction_artifacts_v1 import write_case,verify_case,QUANTILES
    from multistation_dataset import CHANNEL_CODES,ModelInputs
    from multistation_scaling import ChannelScaler,MultistationScaler
    from multistation_torch_data import collate_model_inputs
    from interpolation_anchored_models_v1 import visible_anchor
    device=torch.device('cuda:0');real=real_checks(torch,np,device)
    params={c:ChannelScaler('identity',10.*(i+1),float(i+2)) for i,c in enumerate(CHANNEL_CODES)}
    scaler=MultistationScaler('synthetic_only',CHANNEL_CODES,params,'synthetic')
    values=array.array('d',[params[c].center+params[c].scale*(7+2*i) for t in range(3) for i,c in enumerate(CHANNEL_CODES)])
    visible=bytearray([1]*15);artificial=bytearray(15)
    for i in range(5,10):values[i]=float('nan');visible[i]=0;artificial[i]=1
    inputs=ModelInputs((3,5),CHANNEL_CODES,values,visible,artificial,bytearray(15),bytearray(15))
    meta={'station_id':'SYNTHETIC','example_id':'synthetic_inner_conversion','window_steps':3,
        'window_start_utc':'2020-01-01T00:00:00Z','mask_start_utc':'2020-01-01T00:15:00Z',
        'masked_steps_per_channel':1,'parameter_codes':list(reversed(CHANNEL_CODES))}
    condition=collate_model_inputs([inputs],scaler).to(device)
    class Oracle:
        def sample(self,condition,**kwargs):
            if kwargs['num_samples']!=100 or kwargs['sample_chunk_size']!=8:raise AssertionError('Inner sampler budget changed')
            return (visible_anchor(condition).values.unsqueeze(1)+torch.arange(100,device=device,dtype=condition.dtype).reshape(1,100,1,1))*condition[:,10:15].unsqueeze(1)
        def __call__(self,condition):return visible_anchor(condition).values+.25*condition[:,10:15]
    with tempfile.TemporaryDirectory() as folder:
        for kind in ('anchor_v','anchor_tcn','absolute_v','absolute_tcn'):
            rows,details,draws=predict_case(torch,np,Oracle(),kind,condition,scaler,meta,inputs,'synthetic_pool')
            if [r[3] for r in rows]!=list(CHANNEL_CODES):raise AssertionError('Canonical target channel order differs')
            for i,row in enumerate(rows):
                p=params[CHANNEL_CODES[i]];anchor=7+2*i
                expected=[p.center+p.scale*(anchor+99*q) for q in (.05,.25,.5,.75,.95)] if kind.endswith('_v') else [p.center+p.scale*(anchor+.25)]
                if not all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(row[4:],expected)):raise AssertionError('Generator duplicated anchor/center or inverse scale')
            path=Path(folder)/kind;binding={'synthetic_only':True,'model':kind}
            write_case(path,binding,meta,kind,rows,details,draws=draws,np=np)
            if verify_case(path,binding,meta,kind) is None:raise AssertionError('Synthetic case did not commit')
            if draws is not None:
                saved=np.load(path/'draws.npy',allow_pickle=False)
                np.testing.assert_array_equal(saved,draws)
                raw=saved.astype(np.float64)*np.asarray([params[c].scale for c in CHANNEL_CODES])[None,:]+np.asarray([params[c].center for c in CHANNEL_CODES])[None,:]
                np.testing.assert_array_equal(np.quantile(raw,[.05,.25,.5,.75,.95],axis=0,method='linear').T,np.asarray([r[4:] for r in rows]))
    torch.cuda.empty_cache()
    return {'status':'passed_hybrid_inner_prediction_runtime_v1','four_real_branches_and_native_sampler':real,
        'four_new_generator_physical_branches_checked':True,'all_five_channel_layout_checked':True,
        'retained_draw_roundtrip_and_exact_physical_quantiles_checked':True,'synthetic_only':True,
        'real_data_optimizer_steps':0,'synthetic_optimizer_steps':0,'real_targets_accessed':False}
