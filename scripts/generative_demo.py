"""Recompute HSR and native sampling from a validated fixed-case trace."""
from pathlib import Path
import argparse,hashlib,json,time,sys,tarfile,tempfile,shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio
import numpy as np
import torch
from generative_models.hsr.generative import MetricConfig,shared_covariance,minimum_input_fusion,clean_estimate,reference_input,prediction_at_original_state
from generative_models.skyreels.fm_solvers_unipc import FlowUniPCMultistepScheduler

VAE_SHA256='38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'


def digest(tensor):
    value=tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def check(tensor,expected,label):
    if digest(tensor)!=expected:
        raise RuntimeError(f'{label} differs from the recorded trajectory; cached model outputs cannot be reused for this input.')


def trace_settings(trace):
    """Identify the cached example and read its settings from the repository."""
    first_step = trace / 'step_01.pt'
    if not first_step.is_file():
        raise FileNotFoundError(f'Missing example trace: {trace}')
    fingerprint = hashlib.sha256(first_step.read_bytes()).hexdigest()
    metadata = json.loads((ROOT / 'configs/generative_examples.json').read_text())
    matches = [item for item in metadata['cases'].values()
               if item['first_step_sha256'] == fingerprint]
    if len(matches) != 1:
        raise RuntimeError('Unrecognized example trace; use a package linked in this repository.')
    settings = dict(matches[0]['settings'])
    required = ['initial_latent.pt', 'historical_statistics.pt', 'sampling_schedule.pt']
    required += [f'step_{step:02d}.pt' for step in range(1, settings['num_inference_steps'] + 1)]
    missing = [name for name in required if not (trace / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Incomplete example trace: {missing}')
    return settings


def replay(trace,device,stop_after=None,recompute_history=False,settings=None):
    settings = trace_settings(trace) if settings is None else settings
    statistics_path=trace/'historical_statistics.pt'
    statistics=torch.load(statistics_path,map_location='cpu',weights_only=True) if statistics_path.exists() and not recompute_history else None
    z=torch.load(trace/'initial_latent.pt',map_location=device,weights_only=True)
    schedule_path=trace/'sampling_schedule.pt'
    if schedule_path.exists():
        from generative_models.hsr.fixed_schedule import FixedScheduleUniPC
        scheduler=FixedScheduleUniPC(torch.load(schedule_path,map_location='cpu',weights_only=True))
    else:
        scheduler=FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(settings['num_inference_steps'],device=device,shift=settings['shift'])
    generator=torch.Generator(device=device).manual_seed(settings['seed'])
    # Start from the recorded original noise. RNG implementations may differ
    # across devices or PyTorch releases; the first-step input hash verifies it.
    # The original Flow UniPC update does not consume generator state.
    report=[]
    for index,t in enumerate(scheduler.timesteps):
        if stop_after is not None and index>=stop_after:break
        step=index+1;pack=torch.load(trace/f'step_{step:02d}.pt',map_location='cpu',weights_only=True)
        check(z,pack['input_sha256'],f'Step {step} input')
        calls=pack['calls'];assert len(calls) in (1,2)
        assert int(t)==calls[0]['timestep']
        check(z,calls[0]['input_sha256'],f'Step {step} model input')
        raw=calls[0]['prediction'].to(device);used=raw
        hsr_cells=corrected_cells=0;beta_sum=beta_max=0.0
        sigma=scheduler.sigmas[index].to(device)
        if pack['covariances']:
            clean=clean_estimate(z,raw,sigma);proposal=clean.clone();chols=[]
            for number,data in enumerate(pack['covariances']):
                if statistics is None:
                    _,chol,_=shared_covariance(data['references'].to(device),data['valid'].to(device),MetricConfig(**data['config']))
                else:
                    chol=statistics[step][number].to(device)
                check(chol,data['chol_sha256'],f'Step {step} covariance {number}')
                chols.append(chol)
            for number,data in enumerate(pack['fusions']):
                xy=data['target_xy'].numpy();xx=xy[:,0];yy=xy[:,1];plane=data['plane']
                current=clean[:,plane,yy,xx].T
                check(current,data['current_sha256'],f'Step {step} HSR input {number}')
                rho=data['historical_range'].to(device)
                check(rho,data['historical_range_sha256'],f'Step {step} historical range {number}')
                fused,record=minimum_input_fusion(current,data['references'].to(device),data['valid'].to(device),data['anchors'].to(device),chols[data['covariance']],MetricConfig(**data['config']),historical_range=rho)
                check(fused,data['output_sha256'],f'Step {step} HSR output {number}')
                check(record['beta'],data['beta_sha256'],f'Step {step} beta {number}')
                valid_beta=record['beta'][record['selected_reference_valid']]
                hsr_cells+=valid_beta.numel();corrected_cells+=int((valid_beta>0).sum())
                beta_sum+=float(valid_beta.sum())
                if valid_beta.numel():beta_max=max(beta_max,float(valid_beta.max()))
                proposal[:,plane,yy,xx]=fused.T
            check(proposal,pack['proposal_sha256'],f'Step {step} proposal')
            if not torch.equal(proposal,clean):
                assert len(calls)==2
                z_ref=reference_input(z,raw,proposal,sigma)
                check(z_ref,calls[1]['input_sha256'],f'Step {step} reference-model input')
                assert int(t)==calls[1]['timestep']
                used=prediction_at_original_state(z,z_ref,calls[1]['prediction'].to(device),sigma)
            else:assert len(calls)==1
        else:assert len(calls)==1
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16),torch.no_grad():
            z=scheduler.step(used.unsqueeze(0),t,z.unsqueeze(0),return_dict=False,generator=generator)[0].squeeze(0)
        check(z,pack['output_sha256'],f'Step {step} sampler output')
        report.append({'step':step,'covariance_checks':len(pack['covariances']),'fusion_checks':len(pack['fusions']),'all_exact':True,'historical_statistics_cached':statistics is not None,'valid_hsr_cells':hsr_cells,'corrected_cells':corrected_cells,'mean_beta':beta_sum/max(hsr_cells,1),'max_beta':beta_max})
        print(f'HSR replay {step}/{settings["num_inference_steps"]}: exact',flush=True)
    return z,settings,report


def download_case(case):
    from huggingface_hub import hf_hub_download
    metadata = json.loads((ROOT / 'configs/generative_examples.json').read_text())
    item = metadata['cases'][case]
    target = ROOT / 'data/generative' / case
    if target.exists():
        settings = trace_settings(target / 'trace')
        if settings['case'] != case:
            raise RuntimeError(f'Example directory does not match {case}: {target}')
        return target / 'trace'
    archive = Path(hf_hub_download(repo_id=metadata['repo_id'], repo_type='dataset',
                                  filename=item['file'], revision=metadata['revision']))
    digest_file = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest_file.update(block)
    if digest_file.hexdigest() != item['sha256']:
        raise RuntimeError('Example archive checksum mismatch.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='extract-', dir=target.parent) as tmp:
        destination = Path(tmp).resolve()
        with tarfile.open(archive, 'r:gz') as bundle:
            for member in bundle.getmembers():
                path = destination / member.name
                if not path.resolve().is_relative_to(destination) or not (member.isfile() or member.isdir()):
                    raise RuntimeError('Unsafe archive member.')
            bundle.extractall(destination)
        extracted = destination / case
        if trace_settings(extracted / 'trace')['case'] != case:
            raise RuntimeError('Example archive does not match the requested case.')
        shutil.move(str(extracted), target)
    return target / 'trace'


def main():
    p = argparse.ArgumentParser(description='Run HSR and export a corrected video from a fixed example.')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--trace', type=Path, help='Use an already extracted trace directory')
    g.add_argument('--case', choices=['ie_examples', 'sp_examples'], help='Download and run a fixed example')
    p.add_argument('--vae', type=Path, help='Path to Wan2.1_VAE.pth downloaded from the official model repository')
    p.add_argument('--output', type=Path, help='New output directory (default: runs/generative/<case>)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--recompute-history', action='store_true', help='Recompute historical covariance on the recording environment')
    args = p.parse_args()
    if args.device != 'cuda' and not args.device.startswith('cuda:'):
        p.error('The validated examples require an NVIDIA CUDA GPU.')
    if not torch.cuda.is_available():
        p.error('CUDA is unavailable. Install the documented PyTorch CUDA build and use an NVIDIA GPU.')
    if args.vae is None:
        p.error('Specify --vae /path/to/Wan2.1_VAE.pth. Download it from the official Skywork/SkyReels-V2-T2V-14B-540P repository.')
    if args.case:
        args.trace = download_case(args.case)
    if args.output is None:
        args.output = ROOT / 'runs/generative' / (args.case or 'custom')
    settings = trace_settings(args.trace)
    if args.output.exists():raise FileExistsError(f'Refusing to overwrite {args.output}')
    if not args.vae.is_file():raise FileNotFoundError(args.vae)
    h=hashlib.sha256()
    with args.vae.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    if h.hexdigest()!=VAE_SHA256:raise RuntimeError('VAE weights differ from the recorded original model')
    args.output.mkdir(parents=True);device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();z,settings,report=replay(args.trace,device,recompute_history=args.recompute_history,settings=settings);replay_seconds=time.monotonic()-start
    if settings.get('expected_final_latent_sha256'):
        check(z,settings['expected_final_latent_sha256'],'Final latent')
    summary={'precomputed_historical_ranges':True,'all_steps_exact':True,'steps':report,'latent_sha256':digest(z),'replay_seconds':replay_seconds,'fixed_cached_model_outputs':True}
    from generative_models.skyreels.vae import WanVAE
    start=time.monotonic();vae=WanVAE(str(args.vae)).to(device).to(torch.float32)
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16):
        video=vae.decode(z);video=(video/2+0.5).clamp(0,1)
        frames=(video[0].permute(1,2,3,0)*255).cpu().numpy().astype(np.uint8)
    assert frames.shape==(settings['num_frames'],settings['height'],settings['width'],3)
    summary['decoded_frames_sha256']=hashlib.sha256(frames.tobytes()).hexdigest()
    summary['decoded_frames_match_reference']=(summary['decoded_frames_sha256']==settings.get('expected_decoded_frames_sha256'))
    imageio.mimwrite(str(args.output/'corrected.mp4'),frames,fps=settings['fps'],quality=8,output_params=['-loglevel','error'])
    summary['decode_and_export_seconds']=time.monotonic()-start
    if device.type=='cuda':summary['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
    print(json.dumps({k:v for k,v in summary.items() if k!='steps'},indent=2))

if __name__=='__main__':main()
