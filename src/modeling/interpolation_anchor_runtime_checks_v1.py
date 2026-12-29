"""Small synthetic contracts, mandatory on Colab before real training."""
from interpolation_anchor_reference_v1 import anchor_reference,physical_residual_decode

def run_checks(torch,device):
    from interpolation_anchored_models_v1 import (
        InterpolationAnchoredTCN,InterpolationAnchoredVDiffusion,visible_anchor)
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    from multistation_torch_data import masked_huber_loss
    checks=[]
    def ok(name):checks.append(name)
    def same(a,b,*,exact=False,atol=2e-6,rtol=2e-6):
        if exact:
            if not torch.equal(a,b):raise AssertionError('Exact synthetic parity failed')
        else:torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    def rejects(call):
        try:call()
        except ValueError:return
        raise AssertionError('Invalid/poisoned public condition accepted')
    cond=torch.zeros(1,25,8,device=device)
    cond[:,5:10]=1
    for c in range(5):cond[0,c]=torch.arange(8,device=device)*(.5+c)+2
    cond[:,5:10,2:6]=0;cond[:,10:15,2:6]=1;cond[:,:5,2:6]=0
    # Both, left-only, right-only, neither, both in one example.
    for c,positions in ((1,(6,7)),(2,(0,1)),(3,(0,1,6,7))):
        for t in positions:
            cond[0,c,t]=0;cond[0,c+5,t]=0;cond[0,c+15,t]=1
    anchor=visible_anchor(cond)
    flat=lambda x:x[0].transpose(0,1).reshape(-1).detach().cpu().tolist()
    ref,details=anchor_reference(flat(cond[:,:5]),flat(cond[:,5:10]),flat(cond[:,10:15]),(8,5))
    oracle=torch.tensor(list(ref),device=device,dtype=cond.dtype).reshape(8,5).T.unsqueeze(0)
    same(anchor.values,oracle)
    if anchor.counts()!={'target_channel_draws':5,'two_boundary_draws':2,'median_fallback_draws':3}:
        raise AssertionError('Fallback counts differ')
    ok('visible_operator_matches_independent_scalar_oracle_all_boundary_cases')
    poison=cond.clone();poison[:,:5]=torch.where(cond[:,5:10].bool(),cond[:,:5],float('nan'))
    same(visible_anchor(poison,strict=False).values,anchor.values,exact=True)
    poison2=cond.clone();poison2[:,:5]=torch.where(cond[:,5:10].bool(),cond[:,:5],1e10)
    same(visible_anchor(poison2,strict=False).values,anchor.values,exact=True)
    rejects(lambda:visible_anchor(poison))
    ok('hidden_value_nan_and_large_poison_do_not_affect_operator_public_entry_rejects')
    noncontiguous=cond.clone();noncontiguous[0,10,3]=0
    rejects(lambda:visible_anchor(noncontiguous))
    ok('noncontiguous_blocks_rejected')
    # The fold center is applied exactly once after adding residual in scale units.
    raw=11.0+4.0*(anchor.values+0.25)
    for c in range(5):
        for t in range(2,6):
            expected=physical_residual_decode(float(anchor.values[0,c,t]),.25,11.,4.)
            if abs(float(raw[0,c,t])-expected)>1e-6:raise AssertionError('Physical center applied incorrectly')
    ok('physical_decode_center_once_and_zero_residual_anchor')
    common={'base_channels':8,'groups':2,'dilations':(1,)}
    kwargs={**common,'diffusion_steps':50,'beta_start':.0001,'beta_end':.5,'timestep_embedding_dim':8}
    torch.manual_seed(603)
    model=InterpolationAnchoredVDiffusion(**kwargs).to(device)
    original=ParameterizedDiffusion(prediction_type='v',**kwargs).to(device)
    original.load_state_dict(model.state_dict())
    target=torch.where(cond[:,10:15].bool(),anchor.values+.375,torch.zeros_like(anchor.values))
    residual=target-anchor.values;mask=cond[:,10:15]
    generator=lambda seed:torch.Generator(device=device).manual_seed(seed)
    for step in (0,24,49):
        ts=torch.tensor([step],device=device)
        a=model.training_loss(cond,target,mask,timesteps=ts,generator=generator(711))
        b=original.training_loss(cond,residual,mask,timesteps=ts,generator=generator(711))
        same(a,b,exact=True)
        state,noise=original.q_sample(residual,mask,ts,generator=generator(712))
        aa,bb=model.coefficients(ts,cond.dtype)
        native=aa*noise-bb*residual
        same(model.reconstruct_x0(state,native,ts),residual)
    ok('native_v_loss_and_x0_oracle_in_residual_coordinates_steps_0_24_49')
    poisoned_target=torch.where(mask.bool(),target,float('nan'))
    same(model.training_loss(cond,poisoned_target,mask,generator=generator(31)),
         model.training_loss(cond,target,mask,generator=generator(31)),exact=True)
    rejects(lambda:model.training_loss(poison,target,mask,generator=generator(31)))
    rejects(lambda:model.training_loss(cond,target,torch.zeros_like(mask),generator=generator(31)))
    ok('off_mask_target_poison_ignored_bad_condition_and_loss_mask_rejected')
    model.eval();original.eval()
    # 50 reverse steps, a final partial chunk (3 draws in chunks of 2).
    absolute=model.sample(cond,num_samples=3,sample_chunk_size=2,generator=generator(981))
    native=original.sample(cond,num_samples=3,sample_chunk_size=2,generator=generator(981))
    same(absolute,native+anchor.values.unsqueeze(1),exact=True)
    if not torch.all(absolute.masked_select(~mask.bool().unsqueeze(1))==0):raise AssertionError('Samples outside mask nonzero')
    rejects(lambda:model.sample(poison,num_samples=1,generator=generator(982)))
    ok('full_50_step_sample_residual_parity_anchor_once_partial_chunk_and_mask')
    model.train();model.zero_grad(set_to_none=True)
    model.training_loss(cond,target,mask,generator=generator(52)).backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise AssertionError('Nonfinite or missing residual-v gradient')
    ok('finite_v_backward_no_optimizer_step')
    point=InterpolationAnchoredTCN(**common).to(device)
    control=MaskConditionedResidualDilatedTCN(**common).to(device)
    control.load_state_dict(point.state_dict())
    p_loss=masked_huber_loss(point(cond),target,mask)
    c_loss=masked_huber_loss(control(cond),residual,mask)
    same(p_loss,c_loss)
    p_loss.backward();c_loss.backward()
    for p,c in zip(point.parameters(),control.parameters()):same(p.grad,c.grad,atol=4e-6,rtol=4e-5)
    rejects(lambda:point(poison))
    with torch.no_grad():
        for p in point.parameters():p.zero_()
    same(point(cond),anchor.values,exact=True)
    ok('point_residual_huber_loss_gradient_parity_zero_weights_anchor')
    return {'status':'passed_interpolation_anchor_runtime_contracts_v1','checks':checks,
        'synthetic_cases_only':True,'real_data_optimizer_steps':0,'synthetic_model_optimizer_steps':0,
        'device':str(device),'torch':str(torch.__version__),'validation_used':False,'final_test_used':False}
