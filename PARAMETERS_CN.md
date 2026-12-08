# 参数说明（中文）

所有输入均配置 ComfyUI tooltip。标注的是实际接口，不提供未被上游支持的伪参数。节点输出通过标准 ComfyUI socket 连接；Vidu 模型与加速配置使用自定义类型。

## 1. Vidu S3 Model Loader

| 参数 | 类型 / 默认 | 功能 |
|---|---|---|
| variant | 枚举 / editing-mini-int8 | Editing 做视频编辑；Avatar 做音频驱动；Mini Dense，Pro MoE；INT8、W4A8、BF16 对应真实权重目录。 |
| model_root | STRING / ComfyUI models_dir | HF 仓库子目录的公共根路径。 |
| python_executable | STRING / 空 | worker 独立 Python 绝对路径。空时使用主环境 Python，但推荐显式指定独立环境。 |
| gpu_index | INT / 0 | CUDA_VISIBLE_DEVICES 范围内 GPU 索引，单卡。 |

输出 `model` (VIDU_S3_MODEL)：模型配置而非已加载的 ComfyUI MODEL。

### Model Loader 新增可选输入（v0.1.1）

| 参数 | 接口类型 | 功能 |
|---|---|---|
| clip | VIDU_S3_TEXT_ENCODER | T5Gemma 文本编码器及 tokenizer |
| vae | VIDU_S3_VIDEO_VAE | Wan2.2 VAE 源视频、图像和衔接帧编码 |
| light_vae | VIDU_S3_LIGHT_VAE | Vidu 流式视频解码 |
| audio_vae | VIDU_S3_AUDIO_VAE | Avatar 音频 latent 编码 |
| audio_encoder | VIDU_S3_AUDIO_ENCODER | Avatar wav2vec2 语音特征 |
| refiner | VIDU_S3_REFINER | 对应任务的潜空间超分 |

所有可选接口留空均沿用默认模型路径。Editing 不允许连接 Audio VAE/Audio Encoder。组件配置在 worker 内用于实际 ModelConfig，不是通用 CLIP/VAE 对象。

### 6 个新增组件 Loader

| 节点 | 参数 | 功能 / 默认 |
|---|---|---|
| Text Encoder Loader (CLIP) | weights_path | T5Gemma 权重目录或完整分片 glob；默认 google/t5gemma-9b-9b-prefixlm-it |
| Text Encoder Loader (CLIP) | tokenizer_path | tokenizer 目录；空=权重目录 |
| Video VAE Loader | weights_path | Wan2.2_VAE.pth；默认 Wan-AI/Wan2.2-TI2V-5B 目录内 |
| Light VAE Loader | weights_path | GensPI/Vidu-S3/lightvae/decoder.safetensors |
| Audio VAE Loader | weights_path | GensPI/Vidu-S3/audio_vae/model.safetensors |
| Audio Encoder Loader | weights_path | facebook/wav2vec2-base-960h/model.safetensors |
| Refiner Loader | task | editing / avatar，须匹配主模型 |
| Refiner Loader | weights_path | 空=GensPI/Vidu-S3/refiner/<task>/quantized/；可指定权重目录或完整分片 |

路径相对 model_root 或使用绝对路径；支持标准命名权重目录、完整分片 glob 或单文件。组件 Loader 只输出路径配置，不执行独立文本编码、VAE 解码或音频生成；实际权重加载与计算在推理节点执行时发生。所有参数均有中文 tooltip。

## 2. Vidu S3 Acceleration

| 参数 | 默认 | 功能 |
|---|---|---|
| attention | auto | auto=torch SDPA；torch、sage_attention_8bit、sage_attention、flash_attention_2/3/4、xformers 为真实 registry 名称，需安装对应内核；不可用则报错。 |
| offload | auto | auto=disk；disk 从磁盘逐层调度；cpu 在内存缓存；none 禁用 VRAM 管理、要求足够显存。 |
| vram_limit_gib | 0 | 权重管理预算，0=空闲显存减预留值；大于0时取该值与可用预算较小者；none 时不使用此预算。非显存硬上限。 |
| reserve_gib | 6 | 留给激活/KV cache/解码等的 GiB；Pro 初试可取20。 |
| pin_memory | true | CPU/Disk 卸载使用锁页内存，可能加速主机与显卡传输，增加锁页 RAM 占用。 |
| tf32 | false | worker 内 FP32 matmul 允许 TF32；不是主模型量化，可能改变数值结果。 |
| release_comfy_models | true | 运行 worker 前调用 ComfyUI 的模型卸载和缓存释放；后续其他节点可能重新加载模型。 |
| timeout_seconds | 7200 | 单任务 worker 超时；取消或超时终止进程。 |

输出 `acceleration` (VIDU_S3_ACCEL)：供每个推理节点使用。

## 3. Vidu S3 Video Encode（仅 Editing）

| 参数 | 默认 / 类型 | 功能 |
|---|---|---|
| model | VIDU_S3_MODEL | Editing 模型配置（本版 Encoder 也加载整个 pipeline）。 |
| acceleration | VIDU_S3_ACCEL | 注意力和卸载策略。 |
| video | IMAGE | NHWC RGB/RGBA 帧序列，RGBA 舍弃 alpha。 |
| source_fps | 24 | 真实输入帧率；最近邻时间重采样至24 FPS。 |
| num_frames | 49 | 目标24FPS帧数，4n+1且≥5；0自动向下对齐可用帧数。 |
| width | 416 | 基底编码宽度，16的倍数。 |
| height | 624 | 基底编码高度，16的倍数。 |

输出 `source_latent` (LATENT，48通道，含 Vidu 源 latent 标签)、`frame_count` (INT)、`fps` (FLOAT，24)。

## 4. Vidu S3 Editing Sampler / Editing Generate

两个节点输入完全相同，前者只采样，后者采样+解码。

| 参数 | 默认 / 类型 | 功能 |
|---|---|---|
| model | VIDU_S3_MODEL | Editing 模型配置。 |
| acceleration | VIDU_S3_ACCEL | 推理后端性能与显存策略。 |
| prompt | 空 / STRING | 编辑指令；例如 Replace the person with the subject in the reference image, preserve the motion and background. |
| width | 416 | 基底宽，16倍数，不是最终输出宽。 |
| height | 624 | 基底高，16倍数，不是最终输出高。 |
| num_frames | 49 | 24FPS目标帧数4n+1；0自动。连接 source_latent 时必须与其一致或0。 |
| source_fps | 24 | 输入源视频实际FPS；source_latent 模式忽略。 |
| seed | 42 | backbone 初始噪声及 Refiner 种子。 |
| video | IMAGE 可选 | 输入视频帧序列；和 source_latent 二选一。 |
| source_latent | LATENT 可选 | Vidu Video Encode 的专用源 latent；宽高和帧数一致。 |
| audio | AUDIO 可选 | 原音轨，只透传、裁剪或补静音。 |
| references | IMAGE 可选 | 0~2张参考图；batch 先后顺序与 prompt 对应；不填则上游使用源首帧 latent 作参考。 |

Sampler 输出 `latent`（生成 LATENT）、`frame_count`、`fps`。Generate 输出 `images`、`audio`、`fps`、`frame_count`、`width`、`height`、`latent`。

## 5. Vidu S3 Avatar Sampler / Avatar Generate

| 参数 | 默认 / 类型 | 功能 |
|---|---|---|
| model | VIDU_S3_MODEL | Avatar 模型配置。 |
| acceleration | VIDU_S3_ACCEL | 推理后端策略。 |
| first_frame | IMAGE | 首帧，必须单张。 |
| audio | AUDIO | 必须连接，语音/音乐驱动条件；转换48kHz stereo。 |
| prompt | 空 / STRING | 数字人动作、表情、镜头等提示词。 |
| width | 416 | 基底宽，16倍数。 |
| height | 624 | 基底高，16倍数。 |
| num_frames | 49 | 12n+1 且≥25；0按音频长度向上取0.5秒步进。 |
| seed | 42 | 生成及 Refiner 种子。 |
| references | IMAGE 可选 | 本版最多3张；附加人物参考。 |
| timeline_json | 空 / STRING 可选 | 分段提示词 JSON，例如 `[ {"prompt":"She speaks calmly","time_range":[0,1]}, {"prompt":"She smiles","time_range":[1,2]} ]` 对应49帧；必须按顺序无缝覆盖0至目标时长。非空时替代全局prompt。 |

Sampler 输出 `latent`、`frame_count`、`fps`。Generate 输出 `images`、`audio`、`fps`、`frame_count`、`width`、`height`、`latent`。Avatar 输出音频不是新合成语音，是输入音频按上游示例前置1帧静音并与视频时长对齐。

## 6. Vidu S3 Refiner Decode

| 参数 | 类型 | 功能 |
|---|---|---|
| model | VIDU_S3_MODEL | 必须与采样时的 variant 相同。 |
| acceleration | VIDU_S3_ACCEL | 解码阶段的注意力与 offload 策略，可独立设置。 |
| latent | LATENT | Vidu Sampler 或 Generate 产生的完整 generated latent；拒绝源 latent 或普通 latent。 |

输出含义（Decode / 两个 Generate 共享）：

| 输出 | 类型 | 含义 |
|---|---|---|
| images | IMAGE | 解码后的 NHWC float32 RGB 视频帧批次，范围0~1。 |
| audio | AUDIO | 与实际输出时长对齐的音轨；Editing 无输入音频时为 None。 |
| fps | FLOAT | 固定24，接 VHS Video Combine 帧率。 |
| frame_count | INT | 实际解码的帧数；与采样计划不一致时明确报错。 |
| width | INT | 实际解码帧宽（通常是基底宽的2倍）。 |
| height | INT | 实际解码帧高（通常是基底高的2倍）。 |
| latent | LATENT（仅 Generate） | 供复用的 backbone latent，包含解码条件。 |

## 7. 为什么没有这些参数？

- `steps`、`CFG`、`sampler_name`、`scheduler`、`denoise`：本 revision 的 Vidu 蒸馏推理按内部固定调度执行，不能照搬 H3/Wan/KSampler。
- `output_fps`：原生24FPS，外部转帧率或补帧应使用单独节点并同步处理音频。
- `cache_threshold` / `TeaCache` / `BlockCache`：未经真实 Vidu-S3 模型精度、时间一致性及稳定性验证，不实现假加速。
- `GPU all`：上游含 CUDA 专用 Triton kernel；不是仅替换 attention 即可支持 AMD/Intel/MPS。
