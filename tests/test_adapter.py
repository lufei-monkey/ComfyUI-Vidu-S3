import importlib.util, sys, types, unittest, tempfile, json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import common
import worker
# Minimal ComfyUI boundary stub, not a live ComfyUI integration test.
fp=types.ModuleType('folder_paths'); fp.models_dir='/tmp/models'; fp.get_output_directory=lambda:'/tmp/output'; sys.modules['folder_paths']=fp
spec=importlib.util.spec_from_file_location('vidu_test', ROOT/'__init__.py',submodule_search_locations=[str(ROOT)])
pkg=importlib.util.module_from_spec(spec); sys.modules[spec.name]=pkg; spec.loader.exec_module(pkg)
from vidu_test import nodes
from unittest.mock import patch

class LazyAudio(dict):
    pass

class TestMedia(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(len(common.VARIANTS),8)
        for v in common.VARIANTS: self.assertEqual(len(common.model_specs(v)),7 if v.startswith('avatar') else 5)
        self.assertIn('DiffSynth-Studio/Vidu-S3-Repackage',str(common.model_specs('editing-pro-w4a8')))
    def test_video_auto(self):
        self.assertEqual(len(common.normalize_video(torch.zeros(50,2,2,3),24,0)),49)
    def test_video_fps(self):
        self.assertEqual(len(common.normalize_video(torch.zeros(33,2,2,3),16,49)),49)
    def test_video_invalid(self):
        for n in [4,50,53]:
            with self.assertRaises(ValueError): common.normalize_video(torch.zeros(50,2,2,3),24,n)
    def test_audio_mapping(self):
        from collections.abc import Mapping
        class Lazy(Mapping):
            def __iter__(self): return iter(['waveform','sample_rate'])
            def __len__(self): return 2
            def __getitem__(self,k): return {'waveform':torch.ones(1,1,48000),'sample_rate':48000}[k]
        a=common.audio_cpu(Lazy()); self.assertEqual(a['waveform'].shape,(1,1,48000))
        self.assertEqual(common.fit_audio(a,25,head=2000)['waveform'].shape[-1],50000)
        self.assertEqual(common.fit_audio(a,25,head=2000)['waveform'][0,0,0],0)
    def test_avatar(self):
        a={'waveform':torch.zeros(1,1,48000),'sample_rate':48000}
        self.assertEqual(common.avatar_duration(0,a),(25,1.0)); self.assertEqual(common.avatar_duration(49,a),(49,2.0))
        with self.assertRaises(ValueError): common.avatar_duration(41,a)
    def test_shape(self):
        common.check_size(416,624)
        with self.assertRaises(ValueError): common.check_size(415,624)
    def test_latent(self):
        p=dict(vidu_schema=1,kind='source',task='editing',width=32,height=48,num_frames=9,samples=torch.zeros(1,48,3,3,2))
        self.assertIs(common.check_latent(p,'source','editing'),p)
        with self.assertRaises(ValueError): common.check_latent(p,'generated','editing')
        with self.assertRaises(ValueError): common.check_latent({'samples':torch.zeros(1,4,4,4)},'source')
    def test_missing_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'a/b';d.mkdir(parents=True); (d/'model-00001-of-00002.safetensors').write_bytes(b'x')
            with self.assertRaises(ValueError): common.model_files(tmp,'a/b','model-*.safetensors')
            (d/'model-00002-of-00002.safetensors').write_bytes(b'x')
            self.assertEqual(len(common.model_files(tmp,'a/b','model-*.safetensors')),2)

class TestNodes(unittest.TestCase):
    def test_tooltips(self):
        self.assertEqual(len(nodes.NODE_CLASS_MAPPINGS),14)
        for cls in nodes.NODE_CLASS_MAPPINGS.values():
            self.assertTrue(cls.DESCRIPTION)
            for group in cls.INPUT_TYPES().values():
                for name,spec in group.items(): self.assertTrue(spec[1]['tooltip'],name)
    def test_editing_job(self):
        kw=dict(model={'variant':'editing-mini-int8'},prompt='edit',width=32,height=32,seed=42,source_fps=24,num_frames=9)
        j=nodes.editing_job(**kw,video=torch.zeros(9,2,2,3)); self.assertEqual(j['num_frames'],9)
        with self.assertRaises(ValueError): nodes.editing_job(**kw)
        with self.assertRaises(ValueError): nodes.editing_job(**kw,video=torch.zeros(9,2,2,3),references=torch.zeros(3,2,2,3))
    def test_avatar_timeline(self):
        kw=dict(model={'variant':'avatar-mini-int8'},prompt='talk',width=32,height=32,seed=42,num_frames=25,first_frame=torch.zeros(1,2,2,3),audio={'waveform':torch.zeros(1,1,48000),'sample_rate':48000})
        self.assertEqual(nodes.avatar_job(**kw)['time_ranges'],[[0.,1.]])
        with self.assertRaises(ValueError): nodes.avatar_job(**kw,timeline_json='[{"prompt":"x","time_range":[0,0.5]}]')
    def test_generate_outputs(self):
        fake={'images':torch.zeros(9,64,64,3),'audio':None,'fps':24.,'latent':{'samples':torch.zeros(1)}}
        with patch.object(nodes,'run_worker',return_value=fake):
            o=nodes.EditingGenerate().sample({'variant':'editing-mini-int8'},{},prompt='x',width=32,height=32,seed=1,source_fps=24,num_frames=9,video=torch.zeros(9,2,2,3))
            self.assertEqual(len(o),7); self.assertEqual(o[2:6],(24.,9,64,64))
    def test_worker_decode_mock(self):
        class Pipe:
            device='cpu'
            def refine_and_decode(self,inputs,chunks,progress):
                self.chunks=chunks;return torch.zeros(9,3,64,64)
        p=dict(vidu_schema=1,kind='generated',task='editing',variant='editing-mini-int8',samples=torch.zeros(1,48,3,2,2),chunks=[1,1,1],width=32,height=32,num_frames=9,seed=42,audio=None)
        pipe=Pipe();r=worker.decode(pipe,{'variant':p['variant']},p); self.assertEqual(tuple(r['images'].shape),(9,64,64,3));self.assertEqual(len(pipe.chunks),3)
    def test_worker_decode_mismatch(self):
        p=dict(vidu_schema=1,kind='generated',task='editing',variant='editing-mini-int8',samples=torch.zeros(1,48,3,2,2),chunks=[3],width=32,height=32,num_frames=9,seed=42,audio=None)
        with self.assertRaises(ValueError): worker.decode(None,{'variant':p['variant']},p)
    def test_transport_weights_only(self):
        import io
        f=io.BytesIO();torch.save({'samples':torch.zeros(1,48,1,2,2),'audio':None,'chunks':[1],'kind':'source'},f);f.seek(0);r=torch.load(f,weights_only=True);self.assertEqual(r['chunks'],[1])

class TestComponents(unittest.TestCase):
    def fixture(self, root, variant='editing-mini-int8'):
        for role,repo,pattern in common.model_specs(variant):
            file=Path(root)/repo/pattern.replace('*','00001-of-00001')
            file.parent.mkdir(parents=True,exist_ok=True); file.write_bytes(b'x')
    def test_default_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            paths,tokenizer=common.component_paths(tmp,'editing-mini-int8')
            self.assertEqual(len(paths),5); self.assertTrue(Path(tokenizer).is_dir())
    def test_override_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            base=Path(tmp)/'custom';base.mkdir(); (base/'model-00001-of-00001.safetensors').write_bytes(b'x'); (base/'custom.pth').write_bytes(b'x')
            clip=nodes.ViduTextEncoderLoader().load(str(base),'')[0];vae=nodes.ViduVideoVAELoader().load(str(base/'custom.pth'))[0]
            cfg=nodes.ViduModelLoader().load('editing-mini-int8',tmp,'',0,clip=clip,vae=vae)[0]
            paths,tok=common.component_paths(tmp,cfg['variant'],cfg['components'])
            self.assertEqual(paths['vae'],str(base/'custom.pth'));self.assertEqual(tok,str(base));self.assertTrue(paths['text_encoder'].startswith(str(base)))
    def test_wrong_refiner(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            with self.assertRaisesRegex(ValueError,'Refiner task'):
                nodes.ViduModelLoader().load('editing-mini-int8',tmp,'',0,refiner=nodes.ViduRefinerLoader().load('avatar','')[0])
    def test_audio_editing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            with self.assertRaises(ValueError): nodes.ViduModelLoader().load('editing-mini-int8',tmp,'',0,audio_vae=nodes.ViduAudioVAELoader().load('bad')[0])
    def test_missing_override_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            with self.assertRaises(FileNotFoundError): nodes.ViduModelLoader().load('editing-mini-int8',tmp,'',0,vae=nodes.ViduVideoVAELoader().load('missing.pth')[0])
    def test_refiner_default_and_avatar_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp,'avatar-mini-int8')
            cfg=nodes.ViduModelLoader().load('avatar-mini-int8',tmp,'',0,refiner=nodes.ViduRefinerLoader().load('avatar','')[0],audio_vae=nodes.ViduAudioVAELoader().load('GensPI/Vidu-S3/audio_vae/model.safetensors')[0],audio_encoder=nodes.ViduAudioEncoderLoader().load('facebook/wav2vec2-base-960h/model.safetensors')[0])[0]
            paths,_=common.component_paths(tmp,cfg['variant'],cfg['components']);self.assertEqual(len(paths),7)

if __name__=='__main__': unittest.main()
