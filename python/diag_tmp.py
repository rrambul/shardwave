import sys,tempfile,pathlib; sys.path.insert(0,'python/tests')
import numpy as np, torch
import test_models as t
from tiny_hub import save_model
from shardwave_worker import gpt2
from shardwave_worker.load import load_files
import json
print(torch.__version__, torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(), 'mkl',torch.backends.mkl.is_available())
a=gpt2.Model; torch.manual_seed(0); full=a(a.Config.from_json(t.CONFIGS[a]),0,4).eval().requires_grad_(False)
from tokenizers import Tokenizer; from tokenizers.models import WordLevel
d=pathlib.Path(tempfile.mkdtemp()); save_model(full,t.CONFIGS[a],d); tk=Tokenizer(WordLevel({f"w{i}":i for i in range(31)}|{"[end]":31},unk_token="[end]")); tk.save(str(d/'tokenizer.json'))
F=lambda f:d/f
def L(x,y): return load_files("m",a,F,x,y,t.CPU)[0][f"m/{x}:{y}"]
def cmp(n,x,y): print(f"{n:45s} equal={np.array_equal(x,y)} max={np.abs(x-y).max():.2e}")
mem=lambda: t.run([t.part(full,0,4)],t.PROMPT)
for k in range(3):
    m=mem(); w=t.run([L(0,4)],t.PROMPT); s=t.run([L(0,2),L(2,4)],t.PROMPT)
    cmp('memory split vs memory whole',t.run([t.part(full,0,2),t.part(full,2,4)],t.PROMPT),m); cmp('memory whole twice',mem(),m)
    cmp('loaded whole vs memory whole',w,m); cmp('loaded split vs loaded whole',s,w); cmp('loaded whole twice',t.run([L(0,4)],t.PROMPT),w)
def al(m): return {n:p.data_ptr()%64 for n,p in m.state_dict().items() if p.data_ptr()%64}
lay=L(0,4); mod=lay.model if hasattr(lay,'model') else lay._model
print('unaligned loaded',al(mod)); print('unaligned memory',al(full))
print('weights equal',all(torch.equal(x,mod.state_dict()[n]) for n,x in full.state_dict().items()), 'strides', [ (n) for n,x in full.state_dict().items() if x.stride()!=mod.state_dict()[n].stride()])
print('--- does memory placement explain it?')
import copy
from shardwave_worker.stages import LayerStage
def aligned(st):
    m=copy.deepcopy(st.model); m.load_state_dict({n:p.clone() for n,p in st.model.state_dict().items()},assign=True); return LayerStage(m.eval().requires_grad_(False),t.CPU)
cmp('loaded, weights copied to aligned memory, vs memory whole',t.run([aligned(L(0,4))],t.PROMPT),mem())
def shifted(x,off):
    b=np.empty(x.nbytes+128,np.uint8); s=(-b.ctypes.data)%64+off; y=b[s:s+x.nbytes].view(x.dtype).reshape(x.shape); y[...]=x; return y
def study(name,whole,a,b,toks):
    w=t.run([whole],toks); x=t.run([a],toks); cmp(name+' split vs whole, same file',t.run([b],x),w)
    for o in (0,4,8,16,32): cmp(f'{name} activation at offset {o}',t.run([b],shifted(x,o)),w)
study('tiny',L(0,4),L(0,2),L(2,4),t.PROMPT)
from shardwave_worker.load import load
def G(x,y): return load("gpt2",x,y,t.CPU)[0][f"gpt2/{x}:{y}"]
g=np.arange(200,216)[None]
study('gpt2',G(0,12),G(0,6),G(6,12),g)
