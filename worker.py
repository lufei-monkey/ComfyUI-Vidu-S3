"""One isolated DiffSynth process per job; no mutations of ComfyUI's runtime."""
import argparse, os, importlib, traceback
from pathlib import Path
import torch
from common import *

def select_attention(name):
    # Worker-only setting; initialize registry safely, then select a registered backend.
    os.environ['DIFFSYNTH_ATTENTION_IMPLEMENTATION']='torch'
    registry=importlib.import_module('diffsynth.core.attention.registry')
    att=importlib.import_module('diffsynth.core.attention.attention')
    if name=='sage_attention_8bit':
        from diffsynth.utils.custom_ops import sage_attention_8bit
        registry.register_attention_implementation(name,sage_attention_8bit)
    available=registry.list_attention_implementations()
    if name=='auto':
        # SDPA is a safe default and may itself use fused flash kernels.
        name='torch'
    if name not in available: raise RuntimeError(f'Attention {name} unavailable. Registered: {available}. Try torch.')
    att.ATTENTION_IMPLEMENTATION=name
    print(f'[Vidu] attention={name}; available={available}',flush=True)

def make_pipe(cfg,accel,operation):
    if not torch.cuda.is_available() or torch.version.hip is not None: raise RuntimeError('This upstream requires NVIDIA CUDA/Triton. CPU, AMD, Intel not supported by this version.')
    device=torch.device('cuda',cfg['gpu_index']); torch.cuda.set_device(device)
    cap=torch.cuda.get_device_capability(device)
    if cap[0]<8 or not torch.cuda.is_bf16_supported(): raise RuntimeError(f'Vidu requires native BF16 and compatible Triton CUDA kernels (SM80+ targeted), detected {cap}')
    import triton
    torch.backends.cuda.matmul.allow_tf32=bool(accel['tf32'])
    select_attention(accel['attention'])
    from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline,ModelConfig
    from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline
    task=cfg['variant'].split('-')[0]
    cls=ViduS3EditingPipeline if task=='editing' else ViduS3AvatarPipeline
    free=torch.cuda.mem_get_info(device)[0]/2**30
    reserve=accel['reserve_gib']
    if free<=reserve+1: raise RuntimeError(f'Only {free:.2f} GiB free; reserve {reserve} GiB')
    budget=min(free-reserve,accel['vram_limit_gib']) if accel['vram_limit_gib']>0 else free-reserve
    mode=accel['offload']; mode='disk' if mode=='auto' else mode
    if mode=='disk': off={'offload_dtype':'disk','offload_device':'disk','onload_dtype':'disk','onload_device':'disk'}
    elif mode=='cpu': off={'offload_dtype':torch.bfloat16,'offload_device':'cpu','onload_dtype':torch.bfloat16,'onload_device':'cpu'}
    else: off={}
    if off: off.update(preparing_dtype=torch.bfloat16,preparing_device=str(device),computation_dtype=torch.bfloat16,computation_device=str(device),pin_memory=accel['pin_memory'])
    # Use the upstream full pipeline for reliable component discovery. In split mode it reloads per job.
    models=[]
    paths,tokenizer=component_paths(cfg['model_root'],cfg['variant'],cfg.get('components'),operation=operation)
    for role,repo,pattern in model_specs(cfg['variant']):
        if role not in paths: continue
        path=paths[role]
        print(f'[Vidu] {role}: {path}',flush=True)
        kwargs=off.copy()
        if role=='audio_vae': kwargs={'computation_dtype':torch.float32}
        elif role=='wav2vec': kwargs={}
        models.append(ModelConfig(path=path,skip_download=True,**kwargs))
    print(f'[Vidu] {torch.cuda.get_device_name(device)} SM{cap[0]}{cap[1]}; free={free:.2f} GiB budget={budget:.2f} GiB offload={mode}',flush=True)
        # T5Gemma Attention compatibility
    # Only patch the isolated worker process.
    original_init = None

    if 'text_encoder' in paths:
        from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

        original_init = T5GemmaEncoderModel.__init__

        def compatible_init(self, config, *args, **kwargs):
            if getattr(config, "_attn_implementation", None) == "sdpa":
                if not getattr(type(self), "_supports_sdpa", False):
                    config._attn_implementation = "eager"
                    print(
                        "[Vidu] T5Gemma Attention: sdpa -> eager",
                        flush=True
                    )

            return original_init(self, config, *args, **kwargs)

        T5GemmaEncoderModel.__init__ = compatible_init

    try:
        pipe = cls.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=str(device),
            model_configs=models,
            tokenizer_config=(
                ModelConfig(
                    path=tokenizer,
                    skip_download=True
                ) if tokenizer else None
            ),
            vram_limit=budget if mode != 'none' else None
        )
    finally:
        if original_init is not None:
            T5GemmaEncoderModel.__init__ = original_init
    required=[{'refiner':'refiner_dit'}.get(k,k) for k in paths]+(['tokenizer'] if tokenizer else [])
    for k in required:
        if getattr(pipe,k,None) is None: raise RuntimeError(f'Upstream failed to identify component {k}; check weight layout and pinned backend')
    return pipe

def pil(x):
    from PIL import Image
    return [Image.fromarray(a.numpy()) for a in (x.clamp(0,1)*255).round().to(torch.uint8)]

def progress(iterable,desc=None,**kw):
    try: total=len(iterable)
    except TypeError: total=0
    print(f'[Vidu] {desc}: {total} chunks',flush=True)
    for i,item in enumerate(iterable):
        yield item
        print(f'[Vidu] {desc}: {i+1}/{total}',flush=True)

def sample(pipe,cfg,job):
    from diffsynth.models.vidu_s3_moe_dit import ViduS3MoEDiT
    task=cfg['variant'].split('-')[0]; w,h,n=job['width'],job['height'],job['num_frames']
    refs=pil(job['references']) if job.get('references') is not None else None
    audio=job.get('audio'); source=job.get('source_latent')
    shared={'height':h,'width':w,'seed':job['seed'],'rand_device':'cpu','cfg_scale':1.0,'reference_images':refs}
    if task=='editing':
        shared.update(prompt=job['prompt'],video=pil(job['video']) if source is None else None)
        if source is not None:
            check_latent(source,'source','editing')
            shared.update(source_latent=source['samples'].to(pipe.device,torch.bfloat16),num_frames=n,duration=n/24,grid=(h//16,w//16))
    else:
        import torchaudio
        wav=audio['waveform']; sr=audio['sample_rate']
        if sr!=48000: wav=torchaudio.functional.resample(wav,sr,48000)
        if wav.shape[1]==1: wav=wav.repeat(1,2,1)
        shared.update(first_frame=pil(job['first_frame'])[0],audio=wav,duration=job['duration'],prompts=job['prompts'],time_ranges=job['time_ranges'])
        audio=fit_audio({'waveform':wav,'sample_rate':48000},n,head=2000)
    pos,neg={},{}
    for unit in pipe.units:
        if source is not None and type(unit).__name__ in ('ViduS3EditingUnit_ShapeChecker','ViduS3EditingUnit_InputVideoEmbedder'): continue
        shared,pos,neg=pipe.unit_runner(unit,pipe,shared,pos,neg)
    method=getattr(pipe,'generate_'+task+('_moe' if isinstance(pipe.dit,ViduS3MoEDiT) else ''))
    chunks=method(shared,progress)
    lengths=[int(x.shape[2]) for x in chunks]
    packet={'vidu_schema':1,'kind':'generated','task':task,'variant':cfg['variant'],'samples':torch.cat([x.detach().cpu() for x in chunks],2),'chunks':lengths,'width':w,'height':h,'num_frames':n,'seed':job['seed'],'audio':fit_audio(audio,n),'runtime':{'python_executable':cfg['python_executable'],'gpu_index':cfg['gpu_index']}}
    if task=='avatar': packet['context']={k:shared[k].detach().cpu() for k in ('hr_reference','audio_ref')}
    return check_latent(packet,'generated',task)

def decode(pipe,cfg,packet):
    task=cfg['variant'].split('-')[0]
    check_latent(packet,'generated',task)
    if packet['variant']!=cfg['variant']: raise ValueError('Sampler/decoder model variant mismatch')
    lengths=packet['chunks']; expected=[1]*packet['samples'].shape[2] if task=='editing' else [1]+[3]*((packet['samples'].shape[2]-1)//3)
    if lengths!=expected or sum(lengths)!=packet['samples'].shape[2]: raise ValueError('Invalid Vidu chunk layout')
    chunks=[x.to(pipe.device,torch.bfloat16).contiguous() for x in packet['samples'].split(lengths,dim=2)]
    inputs={'seed':packet['seed']}
    if task=='avatar': inputs.update({k:packet['context'][k].to(pipe.device) for k in ('hr_reference','audio_ref')})
    frames=pipe.refine_and_decode(inputs,chunks,progress)
    # Upstream outputs T,C,H,W in [-1,1]. Use official conversion convention.
    images=frames.float().clamp(-1,1).add(1).mul(.5).permute(0,2,3,1).contiguous().cpu()
    if len(images)!=packet['num_frames']: raise RuntimeError(f'Decoder frame count mismatch: expected {packet["num_frames"]}, got {len(images)}')
    return {'images':images,'audio':fit_audio(packet.get('audio'),len(images)),'fps':FPS}

@torch.no_grad()
def execute(job):
    cfg=job['model']; op=job['operation']; task=cfg['variant'].split('-')[0]
    pipe=make_pipe(cfg,job['accel'],op)
    if op=='encode':
        from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingUnit_InputVideoEmbedder
        if task!='editing': raise ValueError('Source video encoding is Editing only')
        w,h,n=job['width'],job['height'],job['num_frames']
        s=ViduS3EditingUnit_InputVideoEmbedder().process(pipe,pil(job['video']),h,w,n)['source_latent'].detach().cpu()
        return {'latent':check_latent({'vidu_schema':1,'kind':'source','task':'editing','samples':s,'width':w,'height':h,'num_frames':n},'source','editing')}
    if op=='decode': return decode(pipe,cfg,job['latent'])
    packet=sample(pipe,cfg,job)
    if op=='sample': return {'latent':packet}
    result=decode(pipe,cfg,packet); result['latent']=packet; return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('request'); parser.add_argument('response'); args=parser.parse_args()
    try:
        os.environ['DIFFSYNTH_SKIP_DOWNLOAD']='True'; os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
        job=torch.load(args.request,map_location='cpu',weights_only=True)
        result=execute(job); torch.save(result,args.response)
        print('[Vidu] completed',flush=True)
    except Exception:
        traceback.print_exc(); raise SystemExit(1)
