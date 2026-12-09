"""ComfyUI adapter: CPU media transport + isolated Vidu worker."""
import os, sys, time, json, math, uuid, signal, tempfile, subprocess, re
from pathlib import Path
import torch
import folder_paths
from .common import (VARIANTS, ATTENTION, FPS, images_cpu, audio_cpu, normalize_video, avatar_duration, check_size, check_latent, component_paths, stage_roles)

ROOT=Path(__file__).resolve().parent
CATEGORY='Vidu-S3'


def inp(kind,tip,**kwargs): return (kind,{'tooltip':tip,**kwargs})
def choice(values,tip,default=None): return inp(values,tip,default=default or values[0])
def integer(default,tip,minimum=0,maximum=100000,step=1): return inp('INT',tip,default=default,min=minimum,max=maximum,step=step)
def floating(default,tip,minimum=0,maximum=10000,step=.1): return inp('FLOAT',tip,default=default,min=minimum,max=maximum,step=step)
def boolean(default,tip): return inp('BOOLEAN',tip,default=default)
def string(default,tip,multiline=False): return inp('STRING',tip,default=default,multiline=multiline)

MODE = choice(['avatar','editing'],'运行模式。avatar=数字人驱动；editing=视频编辑。该模式会决定哪些输入必须连接。','editing')
MODEL=inp('VIDU_S3_MODEL','连接 Vidu S3 Model Loader；模型运行配置，不是通用 ComfyUI MODEL。')
ACCEL=inp('VIDU_S3_ACCEL','连接 Vidu S3 Acceleration；控制独立推理进程的显存及注意力。')
VIDEO=inp('IMAGE','视频帧批次 [N,H,W,C]，可接 VHS Load Video 的 IMAGE。')
AUDIO=inp('AUDIO','音频 waveform [1,C,T] + sample_rate，支持 VHS LazyAudioMap。Editing 可作为源音轨透传；Avatar 用作驱动。')
REF=inp('IMAGE','参考图批次；Editing 最多2张，Avatar 最多3张。顺序对应提示词。')
SOURCE=inp('LATENT','本插件 Video Encode 输出的 48 通道源视频 latent；不是通用 H3/Wan latent。与 video 二选一。')
GENERATED=inp('LATENT','本插件 Sampler / Generate 输出的生成 latent，必须保留 Vidu 元数据及 Avatar 条件。')
WIDTH=integer(416,'基底生成宽度，16倍数；Refiner 通常输出2倍宽，最终以解码实际宽度为准。',16,2048,16)
HEIGHT=integer(624,'基底生成高度，16倍数；Refiner 通常输出2倍高，最终以解码实际高度为准。',16,2048,16)
FRAMES=integer(49,'目标24FPS帧数；Editing 4n+1且至少5；Avatar 12n+1且至少25。0自动从源视频/音频推导。',0,100001)
SOURCE_FPS=floating(24,'输入原始帧率；按时间轴最近邻重采样到模型原生24FPS，不是补帧。',.01,240,.001)
SEED=integer(42,'随机种子；固定种子可复用同配置噪声，不保证不同显卡逐位一致。',0,2**64-1)
PROMPT=string('','编辑指令或数字人动作描述；无需伪造 CFG/steps 参数。',True)


# Use ComfyUI's local model registry; no network requests or directory creation.
# Keep original HF layouts usable via separately labelled scan roots.
_LOCAL_ROOTS = {
    'dit': ('vidu_s3_backbone', 'vidu_s3/backbone'),
    'text_encoder': ('text_encoders', 'text_encoders'),
    'vae': ('vae', 'vae'),
    'light_vae': ('vidu_s3_light_vae', 'vidu_s3/light_vae'),
    'audio_vae': ('vidu_s3_audio_vae', 'vidu_s3/audio_vae'),
    'wav2vec': ('vidu_s3_speech_encoder', 'vidu_s3/speech_encoder'),
    'refiner': ('vidu_s3_refiner', 'vidu_s3/refiner'),
}
_HF_ROOTS = {
    'dit': [('diffusion_models', 'diffusion_models'), ('hf_editing_mini', 'GensPI/Vidu-S3/editing-mini/backbone'),
            ('hf_avatar_mini', 'GensPI/Vidu-S3/avatar-mini/backbone'),
            ('hf_editing_pro', 'DiffSynth-Studio/Vidu-S3-Repackage/editing-pro'),
            ('hf_avatar_pro', 'DiffSynth-Studio/Vidu-S3-Repackage/avatar-pro')],
    'text_encoder': [('hf_t5gemma', 'google/t5gemma-9b-9b-prefixlm-it')],
    'vae': [('hf_wan22', 'Wan-AI/Wan2.2-TI2V-5B')],
    'light_vae': [('hf_lightvae', 'GensPI/Vidu-S3/lightvae')],
    'audio_vae': [('hf_audio_vae', 'GensPI/Vidu-S3/audio_vae')],
    'wav2vec': [('hf_wav2vec', 'facebook/wav2vec2-base-960h')],
    'refiner': [('hf_refiner', 'GensPI/Vidu-S3/refiner')],
}
_EXTENSIONS = {'.safetensors', '.pth', '.pt', '.bin', '.ckpt'}
_SELECT = '-- select local weights --'
_SAME_TOKENIZER = '-- same as weights --'
_SHARD = re.compile(r'^(.*)-(\d+)-of-(\d+)\.safetensors$')


def _register_local_paths():
    for category, relative in list(_LOCAL_ROOTS.values()) + [item for roots in _HF_ROOTS.values() for item in roots]:
        if category in ('vae', 'text_encoders', 'diffusion_models'):
            continue  # retain native registry and extra_model_paths.yaml
        category = category if category.startswith('vidu_s3_') else 'vidu_s3_' + category
        folder_paths.add_model_folder_path(category, str(Path(folder_paths.models_dir) / relative))
        roots, exts = folder_paths.folder_names_and_paths[category]
        folder_paths.folder_names_and_paths[category] = (roots, set(exts) | _EXTENSIONS)


def _local_entries(role):
    # label -> (registered category, representative file, group glob or None)
    entries = {}
    sources = [_LOCAL_ROOTS[role]] + _HF_ROOTS.get(role, [])
    for index, (category, relative) in enumerate(sources):
        cat = category if category in ('vae','text_encoders','diffusion_models') or category.startswith('vidu_s3_') else 'vidu_s3_' + category
        for name in folder_paths.get_filename_list(cat):
            file = Path(name)
            if file.suffix.lower() not in _EXTENSIONS:
                continue
            shard = _SHARD.fullmatch(file.name)
            glob = None
            if shard:
                glob = f'{shard[1]}-*-of-{shard[3]}.safetensors'
            label = (file.parent / glob).as_posix() if glob else file.as_posix()
            if index:
                label = relative + '/' + label
            entries.setdefault(label, (cat, name, glob))
    return entries


def _weights_choice(role):
    return choice([_SELECT] + sorted(_local_entries(role)), '选择已存在的本地权重；带 * 的选项为完整分片组，不会联网下载。')


def _resolve_weights(role, name):
    entry = _local_entries(role).get(name)
    if entry is None:
        raise FileNotFoundError(f'{role}: 请选择已存在的本地模型，当前值 {name!r}。旧工作流请重新选择。')
    category, representative, group = entry
    path = folder_paths.get_full_path(category, representative)
    if path is None:
        raise FileNotFoundError(f'本地模型已移动或删除: {name}')
    path = Path(path)
    return str(path.parent / group if group else path)


def _tokenizer_entries():
    entries = {}
    for label, (category, representative, _) in _local_entries('text_encoder').items():
        file = folder_paths.get_full_path(category, representative)
        if file:
            directory = Path(file).parent
            if any((directory / n).is_file() for n in ('tokenizer.json','tokenizer.model','spiece.model')):
                entries[Path(label).parent.as_posix()] = str(directory)
    return entries


_register_local_paths()

def run_worker(model,accel,operation,**data):
    py=Path(model['python_executable']).expanduser() if model['python_executable'] else Path(sys.executable)
    if not py.is_file(): raise FileNotFoundError(f'Worker Python not found: {py}. Install separate env and set python_executable.')
    if accel['release_comfy_models']:
        import comfy.model_management as mm
        mm.unload_all_models(); mm.soft_empty_cache()
    from comfy.model_management import throw_exception_if_processing_interrupted
    throw_exception_if_processing_interrupted()
    logdir=Path(folder_paths.get_output_directory())/'Vidu-S3'/'logs'; logdir.mkdir(parents=True,exist_ok=True)
    logpath=logdir/(uuid.uuid4().hex+'.log')
    with tempfile.TemporaryDirectory(prefix='vidu-s3-') as temp:
        request=Path(temp)/'request.pt'; response=Path(temp)/'response.pt'
        torch.save({'model':model,'accel':accel,'operation':operation,**data},request)
        env=os.environ.copy(); env.pop('PYTHONPATH',None); env.pop('PYTHONHOME',None)
        env['PYTHONUNBUFFERED']='1'; env['DIFFSYNTH_SKIP_DOWNLOAD']='True'; env['HF_HUB_OFFLINE']='1'; env['TRANSFORMERS_OFFLINE']='1'
        if accel['tf32']: env.pop('NVIDIA_TF32_OVERRIDE',None)
        else: env['NVIDIA_TF32_OVERRIDE']='0'
        with logpath.open('w',encoding='utf-8') as f:
            p=subprocess.Popen([str(py),str(ROOT/'worker.py'),str(request),str(response)],cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=(os.name=='posix'))
            try:
                deadline=time.monotonic()+accel['timeout_seconds']
                while p.poll() is None:
                    throw_exception_if_processing_interrupted()
                    if time.monotonic()>deadline: raise TimeoutError(f'Vidu timeout. Log: {logpath}')
                    time.sleep(.25)
                if p.returncode or not response.is_file():
                    with logpath.open('rb') as lf:
                        lf.seek(max(0,logpath.stat().st_size-12000)); tail=lf.read().decode('utf-8','replace')
                    raise RuntimeError(f'Vidu worker exit {p.returncode}; log: {logpath}\n{tail}')
            finally:
                if p.poll() is None:
                    if os.name=='posix': os.killpg(p.pid,signal.SIGTERM)
                    else: p.terminate()
                    try: p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name=='posix': os.killpg(p.pid,signal.SIGKILL)
                        else: p.kill()
                        p.wait()
        return torch.load(response,map_location='cpu',weights_only=True)


TEXT_ENCODER=inp('VIDU_S3_TEXT_ENCODER','T5Gemma 文本编码器，本地权重及 tokenizer。')
VIDEO_VAE=inp('VIDU_S3_VIDEO_VAE','Wan2.2 VAE，用于源视频、参考图编码与 Refiner 衔接。')
LIGHT_VAE=inp('VIDU_S3_LIGHT_VAE','Vidu-S3 LightVAE，用于流式视频解码。')
REFINER=inp('VIDU_S3_REFINER','选择与当前任务一致的 Refiner 权重。')
AUDIO_VAE=inp('VIDU_S3_AUDIO_VAE','仅 Avatar 采样必需；解码无需重新编码音频。')
SPEECH_ENCODER=inp('VIDU_S3_AUDIO_ENCODER','仅 Avatar 采样必需：wav2vec2 语音特征。')


def _stage_model(model, operation, **ports):
    aliases={'text_encoder':'text_encoder','video_vae':'vae','light_vae':'light_vae','audio_vae':'audio_vae','speech_encoder':'wav2vec','refiner':'refiner'}
    components=dict(model.get('components',{}))
    for name,packet in ports.items():
        if packet is not None: components[aliases[name]]=packet
    task=model['variant'].split('-')[0]
    required=stage_roles(model['variant'],operation)
    selected={k:v for k,v in components.items() if k in required}
    cloned={**model,'components':selected}
    component_paths(cloned['model_root'],cloned['variant'],selected,operation=operation)
    return cloned


def _sample_ports(task, generate=False):
    req={'text_encoder':TEXT_ENCODER,'video_vae':VIDEO_VAE}
    if task=='avatar': req.update(audio_vae=AUDIO_VAE,speech_encoder=SPEECH_ENCODER)
    if generate: req.update(refiner=REFINER,light_vae=LIGHT_VAE)
    return req


def _take_ports(kw):
    return {k:kw.pop(k) for k in ('text_encoder','video_vae','audio_vae','speech_encoder','refiner','light_vae') if k in kw}


def _validate_mode(model, mode):
    task=model['variant'].split('-')[0]
    if task != mode:
        raise ValueError(f'mode={mode} 与模型类型 {task} 不一致')


class ViduModelLoader:
    CATEGORY=CATEGORY+'/loaders'; FUNCTION='load'; RETURN_TYPES=('VIDU_S3_MODEL',); RETURN_NAMES=('model',)
    DESCRIPTION='仅选择本地 Vidu-S3 DiT 主模型，不加载 CLIP、VAE 或 Refiner；支持 diffusion_models/unet、vidu_s3/backbone 与原始 HF 目录。'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'variant':choice(VARIANTS,'主模型任务和量化格式，必须匹配所选权重。','editing-mini-int8'),
            'weights_path':_weights_choice('dit'),
            'python_executable':string(os.environ.get('VIDU_S3_PYTHON','/opt/vidu-s3-venv/bin/python' if Path('/opt/vidu-s3-venv/bin/python').is_file() else ''),'独立推理 Python；留空使用 ComfyUI Python。'),
            'gpu_index':integer(0,'当前进程可见 CUDA GPU 索引。',0,63),
        }}
    def load(self,variant,weights_path,python_executable,gpu_index):
        root=str(Path(folder_paths.models_dir).resolve())
        path=_resolve_weights('dit',weights_path)
        # Check complete shards without opening model tensors.
        model={'variant':variant,'model_root':root,'python_executable':python_executable.strip(),'gpu_index':gpu_index,'components':{'dit':{'role':'dit','weights':path}}}
        component_paths(root,variant,model['components'],operation='backbone')
        return (model,)


class _ComponentLoader:
    CATEGORY=CATEGORY+'/loaders/components'; FUNCTION='load'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'weights_path':_weights_choice(cls.ROLE)}}
    def load(self,weights_path):
        return ({'role':self.ROLE,'weights':_resolve_weights(self.ROLE,weights_path)},)


class ViduTextEncoderLoader(_ComponentLoader):
    ROLE='text_encoder'; DEFAULT='google/t5gemma-9b-9b-prefixlm-it'; RETURN_TYPES=('VIDU_S3_TEXT_ENCODER',); RETURN_NAMES=('clip',)
    DESCRIPTION='T5Gemma-9B-9B 文本编码模型与 tokenizer 路径；专用配置接口，不是普通 CLIP 对象。'
    @classmethod
    def INPUT_TYPES(cls):
        fields=super().INPUT_TYPES(); fields['required']['tokenizer_path']=choice([_SAME_TOKENIZER]+sorted(_tokenizer_entries()),'本地 tokenizer 目录；默认使用所选权重所在目录。'); return fields
    def load(self,weights_path,tokenizer_path):
        packet=super().load(weights_path)[0]
        if tokenizer_path in ('',_SAME_TOKENIZER):
            packet['tokenizer']=''
        else:
            choices=_tokenizer_entries()
            if tokenizer_path not in choices: raise FileNotFoundError(f'Tokenizer not found: {tokenizer_path}')
            packet['tokenizer']=choices[tokenizer_path]
        return (packet,)


class ViduVideoVAELoader(_ComponentLoader):
    ROLE='vae'; DEFAULT='Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth'; RETURN_TYPES=('VIDU_S3_VIDEO_VAE',); RETURN_NAMES=('video_vae',)
    DESCRIPTION='Wan2.2 VAE 模型配置：编码源视频、首帧和参考图；Refiner 也用于重编码衔接帧。'


class ViduLightVAELoader(_ComponentLoader):
    ROLE='light_vae'; DEFAULT='GensPI/Vidu-S3/lightvae/decoder.safetensors'; RETURN_TYPES=('VIDU_S3_LIGHT_VAE',); RETURN_NAMES=('light_vae',)
    DESCRIPTION='Vidu-S3 LightVAE 流式解码权重；用于 Refiner 后 latent 转 IMAGE。'


class ViduAudioVAELoader(_ComponentLoader):
    ROLE='audio_vae'; DEFAULT='GensPI/Vidu-S3/audio_vae/model.safetensors'; RETURN_TYPES=('VIDU_S3_AUDIO_VAE',); RETURN_NAMES=('audio_vae',)
    DESCRIPTION='仅 Avatar：将驱动音频编码为音频 latent 条件；在 Decode 节点中不连接也不会报错。'


class ViduAudioEncoderLoader(_ComponentLoader):
    ROLE='wav2vec'; DEFAULT='facebook/wav2vec2-base-960h/model.safetensors'; RETURN_TYPES=('VIDU_S3_AUDIO_ENCODER',); RETURN_NAMES=('speech_encoder',)
    DESCRIPTION='仅 Avatar：wav2vec2 语音特征提取模型，与 Audio VAE 条件共同驱动人物。'


class ViduRefinerLoader(_ComponentLoader):
    ROLE='refiner'; DEFAULT=''; RETURN_TYPES=('VIDU_S3_REFINER',); RETURN_NAMES=('refiner',)
    DESCRIPTION='Vidu-S3 Refiner 权重配置；必须匹配 Editing 或 Avatar。'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'task':choice(['editing','avatar'],'Refiner 类型，必须与主模型任务一致。'),'weights_path':_weights_choice('refiner')}}
    def load(self,task,weights_path):
        path=_resolve_weights('refiner',weights_path)
        return ({'role':self.ROLE,'weights':path,'task':task},)


class ViduAcceleration:
    CATEGORY=CATEGORY+'/loaders'; FUNCTION='configure'; RETURN_TYPES=('VIDU_S3_ACCEL',); RETURN_NAMES=('acceleration',)
    DESCRIPTION='选择 DiffSynth 注意力后端、显存预算、CPU/Disk 卸载。不能让不支持的显卡运行 Triton。'
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'attention':choice(ATTENTION,'auto=PyTorch SDPA（安全默认）；其他后端须预装且 GPU 支持；不静默降级。'),'offload':choice(['auto','disk','cpu','none'],'auto=disk；disk 从磁盘调度权重、cpu 在RAM保存权重、none 全量驻留。'),'vram_limit_gib':floating(0,'权重管理预算 GiB；0 自动依据空闲显存扣除 reserve，不是硬峰值上限。',0,1024,.5),'reserve_gib':floating(6,'从当前空闲显存预留的激活/KV Cache/解码空间 GiB。',0,256,.5),'pin_memory':boolean(True,'CPU/Disk 卸载是否使用锁页内存；内存紧张时关闭。'),'tf32':boolean(False,'独立 worker 中允许 TF32 FP32 matmul；可能改变数值结果。'),'release_comfy_models':boolean(True,'启动 worker 前释放 ComfyUI 已加载模型，避免显存争用，不重启服务。'),'timeout_seconds':integer(7200,'单次后端任务超时秒数，超时或取消时终止 worker。',10,86400)}}
    def configure(self,**kw): return (kw,)


class ViduVideoEncode:
    CATEGORY=CATEGORY+'/latent'; FUNCTION='encode'; RETURN_TYPES=('LATENT','INT','FLOAT'); RETURN_NAMES=('source_latent','frame_count','fps')
    DESCRIPTION='使用 Vidu 对应的 Wan2.2 VAE 编码源视频；仅 Editing。源 latent 可用于多个不同编辑提示词。'
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'model':MODEL,'acceleration':ACCEL,'video_vae':VIDEO_VAE,'video':VIDEO,'source_fps':SOURCE_FPS,'num_frames':FRAMES,'width':WIDTH,'height':HEIGHT}}
    def encode(self,model,acceleration,video,source_fps,num_frames,width,height,video_vae):
        model=_stage_model(model,'encode',video_vae=video_vae)
        if not model['variant'].startswith('editing-'): raise ValueError('Video Encode requires Editing variant')
        check_size(width,height); frames=normalize_video(video,source_fps,num_frames)
        out=run_worker(model,acceleration,'encode',video=frames,width=width,height=height,num_frames=len(frames))
        return out['latent'],len(frames),FPS


def editing_job(model,prompt,width,height,seed,source_fps,num_frames,video=None,audio=None,references=None,source_latent=None):
    if not model['variant'].startswith('editing-'): raise ValueError('Select an Editing model')
    check_size(width,height)
    if (video is None)==(source_latent is None): raise ValueError('Connect exactly one of video or source_latent')
    if source_latent is not None:
        p=check_latent(source_latent,'source','editing'); n=p['num_frames']
        if (width,height)!=(p['width'],p['height']) or num_frames not in (0,n): raise ValueError('Source latent dimensions/frame count must match sampler (num_frames=0 auto)')
        source_latent={**p,'samples':p['samples'].detach().cpu()}
    else:
        video=normalize_video(video,source_fps,num_frames); n=len(video)
    refs=images_cpu(references) if references is not None else None
    if refs is not None and len(refs)>2: raise ValueError('Editing supports at most 2 reference images')
    return dict(prompt=prompt,width=width,height=height,seed=seed,num_frames=n,video=video,source_latent=source_latent,references=refs,audio=audio_cpu(audio))


def avatar_job(model,prompt,width,height,seed,num_frames,first_frame,audio,references=None,timeline_json=''):
    if not model['variant'].startswith('avatar-'): raise ValueError('Select an Avatar model')
    check_size(width,height); image=images_cpu(first_frame)
    if len(image)!=1: raise ValueError('Avatar first_frame must contain exactly one image')
    audio=audio_cpu(audio); n,duration=avatar_duration(num_frames,audio)
    refs=images_cpu(references) if references is not None else None
    if refs is not None and len(refs)>3: raise ValueError('Avatar adapter permits at most 3 reference images')
    if timeline_json.strip():
        rows=json.loads(timeline_json)
        if not isinstance(rows,list) or not rows: raise ValueError('timeline_json must be nonempty array')
        prompts=[]; ranges=[]; last=0.
        for row in rows:
            start,end=map(float,row['time_range']); text=row['prompt']
            if not isinstance(text,str) or not math.isfinite(start+end) or abs(start-last)>1e-5 or end<=start or end>duration+1e-5: raise ValueError('Timeline must be contiguous, ordered, within duration')
            prompts.append(text); ranges.append([start,end]); last=end
        if abs(last-duration)>1e-5: raise ValueError('Timeline must cover whole duration')
    else:
        prompts=[prompt]; ranges=[[0.,duration]]
    return dict(first_frame=image,audio=audio,references=refs,num_frames=n,duration=duration,width=width,height=height,seed=seed,prompts=prompts,time_ranges=ranges)


def output(r,with_latent=False):
    img=r['images']; result=(img,r['audio'],float(r['fps']),int(len(img)),int(img.shape[2]),int(img.shape[1]))
    return result+(r['latent'],) if with_latent else result


class EditingSampler:
    CATEGORY=CATEGORY+'/sampling'; FUNCTION='sample'; RETURN_TYPES=('LATENT','INT','FLOAT'); RETURN_NAMES=('latent','frame_count','fps')
    DESCRIPTION='Editing backbone 流式采样，输出未 Refiner 的 Vidu latent。视频或源 latent 二选一。'
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'model':MODEL,'acceleration':ACCEL,'prompt':PROMPT,'width':WIDTH,'height':HEIGHT,'num_frames':FRAMES,'source_fps':SOURCE_FPS,'seed':SEED,**_sample_ports('editing',getattr(cls,'IS_GENERATE',False))},'optional':{'video':VIDEO,'source_latent':SOURCE,'audio':AUDIO,'references':REF}}
    def sample(self,model,acceleration,**kw):
        model=_stage_model(model,'sample',**_take_ports(kw)); job=editing_job(model,**kw); r=run_worker(model,acceleration,'sample',**job); return r['latent'],job['num_frames'],FPS


class AvatarSampler:
    CATEGORY=CATEGORY+'/sampling'; FUNCTION='sample'; RETURN_TYPES=('LATENT','INT','FLOAT'); RETURN_NAMES=('latent','frame_count','fps')
    DESCRIPTION='Avatar 音频驱动 backbone；48通道 latent 另带音频及高分辨率首帧条件。'
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'model':MODEL,'acceleration':ACCEL,'first_frame':inp('IMAGE','数字人首帧，必须恰好1张。'),'audio':AUDIO,'prompt':PROMPT,'width':WIDTH,'height':HEIGHT,'num_frames':FRAMES,'seed':SEED,**_sample_ports('avatar',getattr(cls,'IS_GENERATE',False))},'optional':{'references':REF,'timeline_json':string('','可选分段提示词 JSON，[{"prompt":"...","time_range":[0,2]}]；覆盖完整时长，无缝且不重叠。',True)}}
    def sample(self,model,acceleration,**kw):
        model=_stage_model(model,'sample',**_take_ports(kw)); job=avatar_job(model,**kw); r=run_worker(model,acceleration,'sample',**job); return r['latent'],job['num_frames'],FPS


OUTPUT_TYPES=('IMAGE','AUDIO','FLOAT','INT','INT','INT')
OUTPUT_NAMES=('images','audio','fps','frame_count','width','height')
class ViduDecode:
    CATEGORY=CATEGORY+'/latent'; FUNCTION='decode'; RETURN_TYPES=OUTPUT_TYPES; RETURN_NAMES=OUTPUT_NAMES
    DESCRIPTION='只加载 Refiner、Video VAE、Light VAE；不加载主模型或文本编码器。Audio VAE 无需连接。'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'latent':GENERATED,'video_vae':VIDEO_VAE,'light_vae':LIGHT_VAE,'refiner':REFINER,'acceleration':ACCEL},'optional':{'audio_vae':AUDIO_VAE,'audio':AUDIO,'model':MODEL}}
    def decode(self,latent,video_vae,light_vae,refiner,acceleration,audio_vae=None,audio=None,model=None):
        p=check_latent(latent,'generated')
        if model is None:
            runtime=p.get('runtime',{})
            model={'variant':p['variant'],'model_root':str(folder_paths.models_dir),'python_executable':runtime.get('python_executable',''),'gpu_index':runtime.get('gpu_index',0),'components':{}}
        if p['variant']!=model['variant']: raise ValueError('Sampler/decoder model variant mismatch')
        effective=_stage_model(model,'decode',video_vae=video_vae,light_vae=light_vae,refiner=refiner)
        if audio is not None:
            p={**p,'audio':audio_cpu(audio)}
        return output(run_worker(effective,acceleration,'decode',latent=p))


class EditingGenerate(EditingSampler):
    IS_GENERATE=True
    CATEGORY=CATEGORY+'/generate'; RETURN_TYPES=OUTPUT_TYPES+('LATENT',); RETURN_NAMES=OUTPUT_NAMES+('latent',)
    DESCRIPTION='Editing 采样+Refiner+LightVAE 一次进程完成；推荐日常使用，减少重复加载。'
    def sample(self,model,acceleration,**kw):
        model=_stage_model(model,'generate',**_take_ports(kw)); return output(run_worker(model,acceleration,'generate',**editing_job(model,**kw)),True)


class AvatarGenerate(AvatarSampler):
    IS_GENERATE=True
    CATEGORY=CATEGORY+'/generate'; RETURN_TYPES=OUTPUT_TYPES+('LATENT',); RETURN_NAMES=OUTPUT_NAMES+('latent',)
    DESCRIPTION='Avatar 采样+Refiner+LightVAE 一次进程完成；音频48kHz双声道，按官方示例前置1帧静音。'
    def sample(self,model,acceleration,**kw):
        model=_stage_model(model,'generate',**_take_ports(kw)); return output(run_worker(model,acceleration,'generate',**avatar_job(model,**kw)),True)


class ViduUnifiedSampler:
    CATEGORY=CATEGORY+'/sampling'; FUNCTION='sample'; RETURN_TYPES=('LATENT','INT','FLOAT'); RETURN_NAMES=('latent','frame_count','fps')
    DESCRIPTION='统一采样节点。通过 mode 在 Avatar / Editing 之间切换；后端会按模式校验输入。注：纯 Python 节点无法动态隐藏端口，未使用端口可留空。'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'mode':MODE,
            'model':MODEL,
            'acceleration':ACCEL,
            'prompt':PROMPT,
            'width':WIDTH,
            'height':HEIGHT,
            'num_frames':FRAMES,
            'seed':SEED,
            **_sample_ports('editing',getattr(cls,'IS_GENERATE',False)),
        }, 'optional':{
            'audio_vae':AUDIO_VAE,'speech_encoder':SPEECH_ENCODER,
            'source_fps':SOURCE_FPS,
            'video':VIDEO,
            'source_latent':SOURCE,
            'source_audio':AUDIO,
            'first_image':inp('IMAGE','Avatar 必需：首帧人物图像，必须恰好1张。'),
            'driving_audio':AUDIO,
            'references':REF,
            'timeline_json':string('','Avatar 可选分段提示词 JSON。',True),
        }}
    def sample(self,mode,model,acceleration,prompt,width,height,num_frames,seed,source_fps=24,video=None,source_latent=None,source_audio=None,first_image=None,driving_audio=None,references=None,timeline_json='',**ports):
        _validate_mode(model,mode)
        model=_stage_model(model,'generate' if getattr(self,'IS_GENERATE',False) else 'sample',**ports)
        if mode=='editing':
            job=editing_job(model,prompt,width,height,seed,source_fps,num_frames,video=video,audio=source_audio,references=references,source_latent=source_latent)
        else:
            if first_image is None or driving_audio is None:
                raise ValueError('Avatar 模式必须连接 first_image 和 driving_audio')
            job=avatar_job(model,prompt,width,height,seed,num_frames,first_image,driving_audio,references=references,timeline_json=timeline_json)
        r=run_worker(model,acceleration,'sample',**job)
        return r['latent'],job['num_frames'],FPS


class ViduUnifiedGenerate(ViduUnifiedSampler):
    IS_GENERATE=True
    CATEGORY=CATEGORY+'/generate'; RETURN_TYPES=OUTPUT_TYPES+('LATENT',); RETURN_NAMES=OUTPUT_NAMES+('latent',)
    DESCRIPTION='统一一体化生成节点。mode=editing 或 avatar；输出图像、音频、fps 和 latent。'
    def sample(self,mode,model,acceleration,prompt,width,height,num_frames,seed,source_fps=24,video=None,source_latent=None,source_audio=None,first_image=None,driving_audio=None,references=None,timeline_json='',**ports):
        _validate_mode(model,mode)
        model=_stage_model(model,'generate' if getattr(self,'IS_GENERATE',False) else 'sample',**ports)
        if mode=='editing':
            job=editing_job(model,prompt,width,height,seed,source_fps,num_frames,video=video,audio=source_audio,references=references,source_latent=source_latent)
        else:
            if first_image is None or driving_audio is None:
                raise ValueError('Avatar 模式必须连接 first_image 和 driving_audio')
            job=avatar_job(model,prompt,width,height,seed,num_frames,first_image,driving_audio,references=references,timeline_json=timeline_json)
        return output(run_worker(model,acceleration,'generate',**job),True)


NODE_CLASS_MAPPINGS={
    'ViduS3ModelLoader':ViduModelLoader,
    'ViduS3Acceleration':ViduAcceleration,
    'ViduS3VideoEncode':ViduVideoEncode,
    'ViduS3EditingSampler':EditingSampler,
    'ViduS3AvatarSampler':AvatarSampler,
    'ViduS3UnifiedSampler':ViduUnifiedSampler,
    'ViduS3Decode':ViduDecode,
    'ViduS3EditingGenerate':EditingGenerate,
    'ViduS3AvatarGenerate':AvatarGenerate,
    'ViduS3UnifiedGenerate':ViduUnifiedGenerate,
}
NODE_DISPLAY_NAME_MAPPINGS={
    'ViduS3ModelLoader':'Vidu S3 Model Loader',
    'ViduS3Acceleration':'Vidu S3 Acceleration',
    'ViduS3VideoEncode':'Vidu S3 Video Encode',
    'ViduS3EditingSampler':'Vidu S3 Editing Sampler',
    'ViduS3AvatarSampler':'Vidu S3 Avatar Sampler',
    'ViduS3UnifiedSampler':'Vidu S3 Unified Sampler',
    'ViduS3Decode':'Vidu S3 Decode',
    'ViduS3EditingGenerate':'Vidu S3 Editing Generate',
    'ViduS3AvatarGenerate':'Vidu S3 Avatar Generate',
    'ViduS3UnifiedGenerate':'Vidu S3 Unified Generate',
}

NODE_CLASS_MAPPINGS.update({'ViduS3TextEncoderLoader':ViduTextEncoderLoader,'ViduS3VideoVAELoader':ViduVideoVAELoader,'ViduS3LightVAELoader':ViduLightVAELoader,'ViduS3AudioVAELoader':ViduAudioVAELoader,'ViduS3AudioEncoderLoader':ViduAudioEncoderLoader,'ViduS3RefinerLoader':ViduRefinerLoader})
NODE_DISPLAY_NAME_MAPPINGS.update({'ViduS3TextEncoderLoader':'Vidu S3 Text Encoder Loader (CLIP)','ViduS3VideoVAELoader':'Vidu S3 Video VAE Loader','ViduS3LightVAELoader':'Vidu S3 Light VAE Loader','ViduS3AudioVAELoader':'Vidu S3 Audio VAE Loader','ViduS3AudioEncoderLoader':'Vidu S3 Speech Encoder Loader','ViduS3RefinerLoader':'Vidu S3 Refiner Loader'})
