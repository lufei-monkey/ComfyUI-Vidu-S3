"""Pure media and model specification helpers shared by ComfyUI and worker."""
import math
from collections.abc import Mapping
from pathlib import Path
import torch

UPSTREAM = '55cae7ba6f128e283db3ddff9e87bf71896349bf'
FPS = 24.0
VARIANTS = [f'{task}-{size}-{precision}' for task in ('editing','avatar') for size, precisions in [('mini',('int8','bf16')),('pro',('w4a8','bf16'))] for precision in precisions]
ATTENTION = ['auto','torch','sage_attention_8bit','sage_attention','flash_attention_2','flash_attention_3','flash_attention_4','xformers']

def model_specs(variant):
    if variant not in VARIANTS: raise ValueError('Unknown model variant')
    task,size,precision = variant.split('-')
    repo = 'GensPI/Vidu-S3' if size=='mini' else 'DiffSynth-Studio/Vidu-S3-Repackage'
    folder = 'bf16' if precision=='bf16' else 'quantized'
    backbone = f'{task}-mini/backbone/{folder}' if size=='mini' else f'{task}-pro/{folder}'
    specs = [('dit',repo,backbone+'/model-*.safetensors'),('refiner','GensPI/Vidu-S3',f'refiner/{task}/quantized/model-*.safetensors'),('light_vae','GensPI/Vidu-S3','lightvae/decoder.safetensors'),('text_encoder','google/t5gemma-9b-9b-prefixlm-it','model-*.safetensors'),('vae','Wan-AI/Wan2.2-TI2V-5B','Wan2.2_VAE.pth')]
    if task=='avatar': specs += [('audio_vae','GensPI/Vidu-S3','audio_vae/model.safetensors'),('wav2vec','facebook/wav2vec2-base-960h','model.safetensors')]
    return specs

def model_files(root, repo, pattern):
    import json,re
    base=Path(root)/repo
    paths=sorted(base.glob(pattern))
    if not paths or any(not p.is_file() or p.stat().st_size==0 for p in paths):
        raise FileNotFoundError(f'Missing local weights: {base}/{pattern}')
    # Hugging Face numbered shards: detect missing shards even without index JSON.
    shards=[re.fullmatch(r'(.*)-(\d+)-of-(\d+)\.safetensors',p.name) for p in paths]
    if any(shards):
        if not all(shards): raise ValueError(f'Mixed shard sets: {base}/{pattern}')
        totals={int(s.group(3)) for s in shards}
        if len({s.group(1) for s in shards})!=1 or len(totals)!=1 or {int(s.group(2)) for s in shards}!=set(range(1,next(iter(totals))+1)):
            raise ValueError(f'Incomplete shard set: {base}/{pattern}')
    for idx in paths[0].parent.glob('*.safetensors.index.json'):
        required=set(json.loads(idx.read_text())['weight_map'].values())
        selected={p.name for p in paths}
        if not (selected & required): continue
        missing=[x for x in required if x not in selected or not (idx.parent/x).is_file()]
        if missing: raise FileNotFoundError(f'{idx}: missing {missing}')
    return [str(p) for p in paths] if len(paths)>1 else str(paths[0])

# Component configurations contain only serializable paths, not live model objects.
COMPONENT_ROLES=('dit','text_encoder','vae','light_vae','audio_vae','wav2vec','refiner')

def stage_roles(variant,operation):
    all_roles={role for role,_,_ in model_specs(variant)}
    stages={'backbone':{'dit'},'encode':{'vae'},'sample':{'dit','text_encoder','vae'},'decode':{'refiner','vae','light_vae'},'generate':all_roles}
    roles=set(stages[operation])
    if operation=='sample' and variant.startswith('avatar-'): roles.update(('audio_vae','wav2vec'))
    return roles


def component_paths(root, variant, overrides=None, operation='generate'):
    root=Path(root).expanduser().resolve()
    overrides=overrides or {}
    roles=stage_roles(variant,operation)
    missing=roles-set(overrides)
    if missing: raise ValueError(f'{operation}: missing explicitly selected local components: {sorted(missing)}')
    paths={}; tokenizer=None
    for role,repo,pattern in model_specs(variant):
        if role not in roles: continue
        override=overrides[role]
        if not isinstance(override,dict) or override.get('role')!=role: raise ValueError(f'Invalid component socket for {role}')
        if role=='refiner' and override.get('task')!=variant.split('-')[0]: raise ValueError('Refiner task must match model variant (editing/avatar)')
        path=Path(override['weights']).expanduser()
        if not path.is_absolute(): path=root/path
        paths[role]=model_files(path,'',Path(pattern).name) if path.is_dir() else model_files(path.parent,'',path.name)
        if role=='text_encoder':
            tok=override.get('tokenizer','').strip()
            tokenizer=Path(tok).expanduser() if tok else (path if path.is_dir() else path.parent)
            if not tokenizer.is_absolute(): tokenizer=root/tokenizer
            if not tokenizer.is_dir() or not any((tokenizer / n).is_file() for n in ('tokenizer.json','tokenizer.model','spiece.model')): raise FileNotFoundError(f'Missing local tokenizer files: {tokenizer}')
    return paths,str(tokenizer) if tokenizer is not None else None


def check_size(width,height):
    if min(width,height)<16 or width%16 or height%16: raise ValueError('Base width and height must be positive multiples of 16 (基底宽高必须为16倍数)')

def images_cpu(x):
    if not isinstance(x,torch.Tensor) or x.ndim!=4 or x.shape[-1] not in (3,4) or min(x.shape[:3])<1:
        raise ValueError('IMAGE must be [frames,height,width,3/4]')
    x=x.detach().cpu().float()[...,:3].contiguous()
    if not torch.isfinite(x).all(): raise ValueError('IMAGE contains NaN/Inf')
    return x.clamp(0,1)

def normalize_video(x,source_fps,num_frames):
    x=images_cpu(x)
    if not math.isfinite(source_fps) or source_fps<=0: raise ValueError('source_fps must be positive')
    count=math.floor((len(x)-1)*FPS/source_fps+1e-7)+1
    n=(count-1)//4*4+1 if num_frames==0 else num_frames
    if n<5 or (n-1)%4 or n>count: raise ValueError(f'Editing requires 4n+1 frames >=5, available at 24fps: {count}; requested: {n}')
    indices=(torch.arange(n,dtype=torch.float64)*source_fps/FPS).round().long().clamp(max=len(x)-1)
    return x.index_select(0,indices)

def audio_cpu(audio):
    if audio is None: return None
    if not isinstance(audio,Mapping): raise ValueError('AUDIO must be a mapping (supports VHS LazyAudioMap)')
    w=audio['waveform']; sr=int(audio['sample_rate'])
    if not isinstance(w,torch.Tensor) or w.ndim!=3 or w.shape[0]!=1 or w.shape[1] not in (1,2) or not w.shape[-1] or sr<=0:
        raise ValueError('AUDIO waveform must be [1,1/2,samples] with positive sample rate')
    w=w.detach().cpu().float().contiguous()
    if not torch.isfinite(w).all(): raise ValueError('AUDIO contains NaN/Inf')
    return {'waveform':w.clamp(-1,1),'sample_rate':sr}

def fit_audio(audio,frames,fps=FPS,head=0):
    if audio is None: return None
    w=audio['waveform']; sr=audio['sample_rate']; length=round(frames/fps*sr)
    if head: w=torch.nn.functional.pad(w,(head,0))
    w=w[...,:length]
    return {'waveform':torch.nn.functional.pad(w,(0,max(0,length-w.shape[-1]))),'sample_rate':sr}

def avatar_duration(n,audio):
    if n==0: n=12*max(2,math.ceil(audio['waveform'].shape[-1]/audio['sample_rate']*2))+1
    if n<25 or (n-1)%12: raise ValueError('Avatar requires 12n+1 frames >=25, duration in 0.5s steps; 0 derives from audio')
    return n,(n-1)/24

def check_latent(packet,kind,task=None):
    if not isinstance(packet,dict) or packet.get('vidu_schema')!=1 or packet.get('kind')!=kind:
        raise ValueError(f'Expected Vidu-S3 {kind} LATENT, not generic H3/Wan/SD latent')
    if task and packet.get('task')!=task: raise ValueError('LATENT task mismatch')
    s=packet.get('samples'); w,h,n=(packet[k] for k in ('width','height','num_frames'))
    check_size(w,h)
    if n < (25 if packet.get('task')=='avatar' else 5) or (packet.get('task')=='avatar' and (n-1)%12):
        raise ValueError('Invalid Vidu latent frame count')
    if not isinstance(s,torch.Tensor) or s.ndim!=5 or tuple(s.shape)!=(1,48,1+(n-1)//4,h//16,w//16) or (n-1)%4:
        raise ValueError('Vidu LATENT shape mismatch: expected [1,48,1+(frames-1)/4,H/16,W/16]')
    if not s.is_floating_point() or not torch.isfinite(s).all(): raise ValueError('Invalid LATENT dtype/values')
    return packet
