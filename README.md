# ComfyUI-Vidu-S3 0.1.1-alpha

独立的 ComfyUI 自定义节点包，基于 DiffSynth-Studio 的 Vidu-S3 Editing / Avatar 推理实现。面向本地权重，模型推理由独立 Python 子进程执行，避免污染 ComfyUI 主环境。**开发预览版：接口、媒体处理及 CPU mock 测试已完成，未在真实 Vidu-S3 权重、CUDA GPU 或实际 ComfyUI 服务中验收。**

## 1. 后端与兼容范围

- 上游固定 revision：`55cae7ba6f128e283db3ddff9e87bf71896349bf`，不是自动跟随 main。源代码：https://github.com/modelscope/DiffSynth-Studio/tree/55cae7ba6f128e283db3ddff9e87bf71896349bf
- 采用上游的 ViduS3EditingPipeline / ViduS3AvatarPipeline、原始 scheduler、chunk KV cache、Refiner 和 LightVAE。没有改变蒸馏采样步数、引入未经验证的 TeaCache 或跳步算法。
- 目标是 NVIDIA CUDA Ampere (SM80/86)、Ada (SM89)、Hopper (SM90)、Blackwell (SM100/120) 中具备相应 Torch/CUDA/Triton 内核及 BF16 能力的设备。不同内核仍可能有架构约束。**并非所有显卡可用**：CPU、AMD ROCm、Intel XPU、Apple MPS、Turing/Volta/Pascal 等不在本版支持范围。没有多卡并行功能。GPU 索引只选择单卡。
- Windows 需要自行提供兼容 CUDA/Triton 的独立 Python；优先 Linux / WSL2。未验证 Windows 原生推理。
- 8 种模型配置：Editing/Avatar × Mini INT8/BF16 与 Pro W4A8/BF16。Pro 必须使用 DiffSynth-Studio/Vidu-S3-Repackage 对应分片；原版 Pro 不应直接混用。Refiner 均使用官方 quantized 权重。BF16 主模型也不等于免 Triton。
- 加速设置通过真实 DiffSynth attention registry、显存管理/offload 接口生效。`auto` 安全默认使用 Torch SDPA（自身可能走 fused kernel）；手动 SageAttention/FlashAttention/xFormers 需在 worker 独立环境安装兼容版本，未注册时明确报错。没有承诺加速倍数。
- 模型下载需要用户接受仓库许可及访问条款；生产/商用前核对 Vidu-S3 Community Model License、各组件许可和 DiffSynth Apache-2.0 许可。插件不附带模型或上游源码。

## 2. 安装（Linux / K8s H200 / 5090）

将 zip 解压后得到 `ComfyUI-Vidu-S3`，复制目录至 `/app/ComfyUI/custom_nodes/`。目录内 `__init__.py` 与 `nodes.py` 应直接可见，避免重复嵌套。创建独立环境（示例 Python3.12、PyTorch CUDA 12.8；如 GPU/驱动需其他版本，请按官方 PyTorch 矩阵替换索引）。请确保磁盘、权限及网络正常。

```bash
cd /app/ComfyUI/custom_nodes/ComfyUI-Vidu-S3
python3.12 -m venv /opt/vidu-s3-venv
PY=/opt/vidu-s3-venv/bin/python
# 子 shell，避免改变当前 Shell 或主环境的 pip 约束
(
  set -e
  unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_REQUIREMENT
  export PIP_CONFIG_FILE=/dev/null
  "$PY" -m pip install 'setuptools<82' wheel packaging
  "$PY" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install -r requirements-worker.txt
  "$PY" -m pip check
  "$PY" -c 'import torch, triton; from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline; from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print("VIDU_IMPORT_OK")'
)
```

如果已有独立兼容环境，直接设置 Loader 的 `python_executable` 为其绝对路径，不必重装。不要在 ComfyUI 主环境运行 `pip install -r requirements-worker.txt`。上述安装组合没有在 H200/5090 实际验证；若依赖解析失败，保留日志，不能把 import OK 当成真实推理 OK。Torch、torchvision、torchaudio 安装时使用相同 wheel 源；不要混装 CUDA 版本。Torch/Triton 需要满足上游及 EntroPack 的要求。

## 3. 模型下载

先使用 `hf auth login` 或已有 HF 凭证，并接受 Vidu/T5Gemma 所需的访问条件。使用明确的 `--variant` 下载所需权重（Pro 很大）。

```bash
PY=/opt/vidu-s3-venv/bin/python
cd /app/ComfyUI/custom_nodes/ComfyUI-Vidu-S3
"$PY" download_models.py --root /app/ComfyUI/models --variant editing-mini-int8
# 如需数字人，额外下载其独有模型（已有共享权重会复用）：
# "$PY" download_models.py --root /app/ComfyUI/models --variant avatar-mini-int8
```

Downloader 按 upstream 示例所用 glob 选择分片、配置和 tokenizer，保留 repo_id 路径，不下载整仓库。检查真实文件是否齐全；某些 tokenizer 文件命名若变化需补充。已有模型可软链接，不要把不同版本权重互换。

```text
models/
  GensPI/Vidu-S3/
    editing-mini/backbone/quantized/model-*.safetensors
    avatar-mini/backbone/quantized/model-*.safetensors
    refiner/editing/quantized/model-*.safetensors
    refiner/avatar/quantized/model-*.safetensors
    lightvae/decoder.safetensors
    audio_vae/model.safetensors
  google/t5gemma-9b-9b-prefixlm-it/  # model-*.safetensors + tokenizer/config
  Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  facebook/wav2vec2-base-960h/model.safetensors  # Avatar only
  DiffSynth-Studio/Vidu-S3-Repackage/  # Pro only
```

模型 Loader 检查本地文件与编号分片；实际 checkpoint 兼容性由 DiffSynth 检查。运行时离线，缺失权重立即报错，不自动从 HF 下载。下载脚本目前不固定 HF revision；应在生产部署时记录快照 commit 和文件校验和。

## 4. 节点与连接

重启 ComfyUI 一次以注册自定义节点（K8s 使用你的正常维护方式；不要直接杀 PID 1）。类别 `Vidu-S3`，共 14 个节点。参数有中文 tooltip，所有节点有 DESCRIPTION。详细参数说明见 [PARAMETERS_CN.md](PARAMETERS_CN.md)。

### 独立组件接口（v0.1.1 新增）

```text
Vidu S3 Text Encoder Loader (CLIP).clip -> Model Loader.clip
Vidu S3 Video VAE Loader.vae -> Model Loader.vae
Vidu S3 Light VAE Loader.light_vae -> Model Loader.light_vae
Vidu S3 Refiner Loader.refiner -> Model Loader.refiner
Vidu S3 Audio VAE Loader.audio_vae -> Model Loader.audio_vae (Avatar only)
Vidu S3 Audio Encoder Loader.audio_encoder -> Model Loader.audio_encoder (Avatar only)
Model Loader.model -> Sampler / Video Encode / Refiner Decode / Generate.model
```

所有新增接口均可选，不接时沿用 v0.1.0 的自动路径。配置节点传递路径，不传递跨进程的 Python 模型对象。组件 `weights_path` 可为绝对路径、相对于 `model_root` 的路径、包含标准命名分片的目录、或文件名 glob；例如 `/app/ComfyUI/models/vae/Wan2.2_VAE.pth`。T5Gemma 分片需完整，tokenizer_path 指向 tokenizer 目录，留空使用权重目录。Refiner task 必须与主模型一致；Editing 不接音频编码模型。实际模型类型由固定版本 DiffSynth 检查，不允许任意其他架构权重。组件节点不独立驻留显存，也不单独输出普通 CLIP、VAE 或 CONDITIONING；每个 worker 仍加载完整 pipeline。采样与解码请使用同一组组件配置。无需重装旧版兼容的 worker 或下载已存在的模型。更新插件文件后重启 ComfyUI 注册新节点。

### Editing 一键（推荐）

```text
VHS Load Video.IMAGE -> Vidu S3 Editing Generate.video
VHS Load Video.AUDIO -> Vidu S3 Editing Generate.audio (可选)
VHS 视频元数据 FPS -> source_fps (或手工填实际 FPS)
Load Image / Image Batch -> references (0~2 张)
Vidu S3 Model Loader.model -> model
Vidu S3 Acceleration.acceleration -> acceleration
Editing Generate.images/audio/fps -> VHS Video Combine
```

VHS 的 FPS socket 如果是 INT 而不是 FLOAT，使用对应转换节点或填实际值。输出始终 24 FPS；请使用实际输出 fps，不要写回输入原帧率。源视频按时间最近邻重采样，不是光流补帧；4n+1 长度截取（自动模式），超长请求直接报错，不无条件重复尾帧。Editing 音频仅作为原音透传/裁剪/补静音，不参与视频生成；无音频返回 None。

### 独立 latent 编辑

```text
Vidu S3 Video Encode.source_latent -> Vidu S3 Editing Sampler.source_latent
Vidu S3 Editing Sampler.latent -> Vidu S3 Refiner Decode.latent
Vidu S3 Refiner Decode.images/audio/fps -> VHS Video Combine
```

Encoder 和 Sampler 输入宽高一致；Sampler 的 num_frames=0 可继承 latent，或填写一致数值。Sampler 的 video 与 source_latent 二选一。每个阶段均需 model、acceleration。这里的 LATENT 是带 Vidu 元数据的专用 dict，`samples` 为 `[1,48,T,H/16,W/16]`；生成 latent 包含 chunk 布局、seed、任务类型等，Avatar 额外携带 `hr_reference`、`audio_ref`。不要接 KSampler、常规 Save/Load Latent（可能丢失元数据）、Wan/H3 VAE 或通用 latent 运算器。独立节点每次启动子进程并重载完整 pipeline；一键节点仅加载一次，较快。

### Avatar

```text
Load Image.IMAGE -> Vidu S3 Avatar Generate.first_frame (单张)
Load Audio.AUDIO -> Vidu S3 Avatar Generate.audio
Avatar Mini INT8 Loader.model -> model
Acceleration.acceleration -> acceleration
Avatar Generate.images/audio/fps -> VHS Video Combine
```

也可使用 Avatar Sampler + Refiner Decode。音频转换为 48kHz 双声道，按上游示例前置 2000 样本（24FPS 下 1 帧）静音，并按实际视频长度补齐/裁剪。Avatar 输出帧数 12n+1、至少25；条件时长=(帧数-1)/24；0 根据音频时长向上取最近0.5秒，最少1秒。

## 5. 首次测试建议（非实测显存承诺）

| 设备 | 模型 | offload | attention | reserve_gib | 首次测试基底宽×高 / 帧数 |
|---|---|---|---|---|---|
| RTX 3090 / 4090 24GB | Editing Mini INT8 | disk | torch | 6 | 256×384 / 25 |
| RTX 5090 32GB | Editing Mini INT8 | disk | torch | 6 | 416×624 / 49 |
| A100 80GB / H100 80GB | Mini INT8 | cpu 或 disk | torch | 10 | 416×624 / 49 |
| H200 141GB级 | Mini INT8 / Pro W4A8 | cpu 或 disk | torch | 20 (Pro) | 416×624 / 49 |

vram_limit_gib=0（根据空闲显存动态计算），先用安全 SDPA 跑通，再尝试 SageAttention 8bit 等加速后端。8/12/16GB 不承诺能跑通，尤其 Refiner 与视频激活可能超显存；disk offload 不等于无限显存。基底宽高不是最终输出宽高，Refiner 一般做2倍空间超分，以节点输出实际宽高为准。较长视频的 latent 和 IMAGE 批次仍占用主机内存/临时磁盘；不是无界实时服务。

## 6. 日志与验收

```bash
# 主机上的日志（最新一次）：
ls -lt /app/ComfyUI/output/Vidu-S3/logs | head
# 查看具体日志文件：
tail -n 100 /app/ComfyUI/output/Vidu-S3/logs/<task-id>.log
```

worker 完整输出含 attention、显卡、显存预算、阶段和 Python traceback；不只显示 exit code。ComfyUI 中断/超时会终止 worker，Linux 进程组一并清理。临时输入输出张量在任务结束后清理，日志保留。插件不将模型加载进 ComfyUI 的 MODEL 管理器；`release_comfy_models` 可释放 ComfyUI 模型缓存。worker 不做跨任务模型常驻，首次任务/分段节点加载有额外耗时；暂无 WebSocket 实时帧输出、多GPU/FSDP、可自由调整的 CFG/steps/denoise strength、音频生成或单独的任意 latent VAE 解码。

本地测试（CPU）：`python -m unittest discover -s tests -v`，仅检查参数、媒体、分片、mock 边界；详见 TEST_RESULTS.txt。真实验收顺序：Loader -> Editing Generate 25/49帧 -> Avatar Generate 25帧 -> 分阶段 latent 节点 -> 逐个 Attention 后端 -> 长视频。记录显存峰值、实际帧数、输出尺寸、音画时长及运行耗时，再用于生产。
