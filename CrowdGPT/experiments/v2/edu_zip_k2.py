import threading
lock=threading.Lock()
import torch,numpy as np,io,zipfile,time,sys
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoModelForCausalLM,AutoConfig
from tokenizers import Tokenizer
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
path=sys.argv[1]
s=Tokenizer.from_file('edu4096.json').decode(np.load('train.npy')[:150000].tolist())
x=torch.tensor(Tokenizer.from_file(path+'/tokenizer.json').encode(s).ids[:257*256],device='cuda').view(-1,257)
def test(tag,parts):
 raw=b''.join(parts)
 for level in (1,6):
    buf=io.BytesIO()
    t=time.perf_counter()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=level) as z:z.writestr('g',raw)
    u=time.perf_counter()
    with zipfile.ZipFile(buf) as z:out=z.read('g')
    v=time.perf_counter()
    assert out==raw
    with lock: print(*tag,level,len(raw),len(buf.getvalue()),round(100*(1-len(buf.getvalue())/len(raw)),3),round(u-t,3),round(v-u,3),flush=True)
def pack(g):
 scale=g.abs().max().float()/(448*6)
 data,scales=[],[]
 for chunk in g.flatten().split(2**24):
    q=NVFP4Tensor.to_nvfp4(chunk.view(-1,128),per_tensor_scale=scale)
    for dst,a in [(data,q.qdata),(scales,q.scale)]:
        dst.append(a.contiguous().view(torch.uint8).cpu().numpy().tobytes())
 return [b''.join(data),b''.join(scales),scale.cpu().numpy().tobytes()]
print('state tokens layout level bytes zip_bytes saved_pct encode_s decode_s',flush=True)
torch.set_num_threads(2)
torch.manual_seed(42)
jobs=[]
with ThreadPoolExecutor(8) as pool:
 for state in ['pretrained','random']:
    cfg=AutoConfig.from_pretrained(path,trust_remote_code=True)
    cfg.dtype=torch.float32
    m=(AutoModelForCausalLM.from_pretrained(path,config=cfg,trust_remote_code=True,dtype=torch.float32) if state=='pretrained' else AutoModelForCausalLM.from_config(cfg,trust_remote_code=True)).float().cuda().eval()
    print(state,m.num_parameters(),file=sys.stderr)
    for i,b in enumerate(x.split(1),1):
        with torch.autocast('cuda',torch.bfloat16):
            loss=torch.nn.functional.cross_entropy(m(b[:,:-1],use_cache=False).logits.flatten(0,1),b[:,1:].flatten())
        loss.backward()
        if i not in [1,16,256]:continue
        g=torch.cat([p.grad.flatten() for p in m.parameters()]).div_(i).bfloat16()
        assert torch.isfinite(g).all()
        parts=pack(g)
        assert len(parts[0])==g.numel()//2
        jobs.append(pool.submit(test,(state,i*256,'dense'),parts))
        vs,indices=[],[]
        for chunk in g.split(2**24):
            blocks=torch.nn.functional.pad(chunk,(0,-chunk.numel()%2048)).view(-1,16,128)
            ix=blocks.float().square().sum(-1).topk(8,dim=1).indices
            vs.append(blocks.gather(1,ix.unsqueeze(-1).expand(-1,-1,128)).flatten())
            indices.append(ix.byte())
        vals,ix=torch.cat(vs),torch.cat(indices)
        jobs.append(pool.submit(test,(state,i*256,'sparse50'),pack(vals)+[ix.byte().cpu().numpy().tobytes()]))
        if state=='pretrained':
            jobs.append(pool.submit(test,(state,i*256,'values_only'),parts[:1]))
            jobs.append(pool.submit(test,(state,i*256,'scales_only'),parts[1:]))
        del g,vs,indices,vals,ix,blocks,parts
    del m,loss
for j in jobs:j.result()
