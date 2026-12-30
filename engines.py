"""Adapters for external CPU inference engines. No remote services."""
import sys
import resource_guard
resource_guard.enter()
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'vendor'))
import numpy as np
import soundfile as sf
import onnxruntime as ort
import sherpa_onnx as sh
import ctypes
_workers=ctypes.CDLL(str(resource_guard.voice_library())).voice_workers
_workers.argtypes=[ctypes.c_int32]
_workers.restype=ctypes.c_int32

RATE = 16000
MODELS = ROOT/'models'
NAMES = {'cam':'3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx',
         'we':'wespeaker_en_voxceleb_CAM++_LM.onnx',
         'res':'wespeaker_en_voxceleb_resnet293_LM.onnx',
         'eres':'3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx'}

def read(path):
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if rate != RATE:
        from scipy.signal import resample_poly
        x = resample_poly(x, RATE, rate)
    if not np.isfinite(x).all():
        raise ValueError('invalid PCM')
    return np.ascontiguousarray(x, dtype='f')

class Encoder:
    def __init__(self, name, threads=2):
        self.graph = Graph('red',threads) if name=='red' else None
        if self.graph:return
        config=sh.SpeakerEmbeddingExtractorConfig(model=str(MODELS/NAMES[name]),num_threads=_workers(1))
        self.session=sh.SpeakerEmbeddingExtractor(config)
    def pair(self,lanes):
        # ReDimNet accepts a dynamic batch with an independent axis per
        # source. There is no concatenation in time or wait for more audio.
        if self.graph is None or lanes.shape[0]!=2:raise ValueError('expected a ReDimNet pair')
        g=self.graph
        return g.session.run(None,{g.input:np.ascontiguousarray(lanes,dtype='f')})[0]
    def __call__(self, x):
        if self.graph:return self.graph(x)
        s=self.session.create_stream()
        s.accept_waveform(RATE, np.ascontiguousarray(x,dtype='f'))
        s.input_finished()
        if not self.session.is_ready(s):
            raise ValueError('insufficient speech')
        return np.array(self.session.compute(s),dtype='f')

class Graph:
    def __init__(self, name, threads=2):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=min(threads,_workers({'tas':3,'red':4}.get(name,2)))
        opt.inter_op_num_threads=1
        opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opt.add_session_config_entry('session.inter_op.allow_spinning','0')
        opt.add_session_config_entry('session.intra_op.allow_spinning','0')
        opt.enable_mem_pattern=False
        self.session=ort.InferenceSession(str(MODELS/(name+'.onnx')),opt,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0].name
        self.sep=name=='tas'
        self.raw=name=='red'
    def __call__(self,x):
        inp=x[None] if self.sep or self.raw else x[None,None]
        y=self.session.run(None,{self.input:inp})[0][0]
        if self.raw:return y
        return y[:,:len(x)] if self.sep else np.exp(y)


class Separator:
    # Load the exact FP32 weights, never quantize audio or skip separation.
    def __init__(self):
        from native import bind,buf
        import hashlib
        self.fn=bind('separator',buf*4)
        self.work=np.empty(0,'f')
        self.weights=None;self.fallback=None
        try:
            file=MODELS/'tas.f32'
            with file.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()=='25156bb1a584380c4de914ebbe211aa89ef7430e47df647379a4c67b7dfe3c8d':
                    self.weights=np.memmap(file,dtype='<f4',mode='r')
        except OSError:pass
    def __call__(self,x):
        if self.weights is not None and 4000<=len(x)<=40000:
            size=(len(x)//16-1)*1792
            if self.work.size<size:self.work=np.empty(2499*1792,'f')
            y=np.empty((2,len(x)),'f')
            if self.fn(np.ascontiguousarray(x),self.weights,self.work,y)==1 and np.isfinite(y).all():return y
        if self.fallback is None:self.fallback=Graph('tas')
        return self.fallback(x)
