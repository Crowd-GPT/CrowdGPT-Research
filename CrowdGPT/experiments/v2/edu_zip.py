import torch,numpy as np,io,zipfile,time,sys
from concurrent.futures import ThreadPoolExecutor
from transformers import GPT2LMHeadModel,GPT2Config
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
    print(*tag,level,len(raw),len(buf.getvalue()),round(100*(1-len(buf.getvalue())/len(raw)),3),round(u-t,3),round(v-u,3),flush=True)
def pack(g):
 q=NVFP4Tensor.to_nvfp4(g.view(-1,128),per_tensor_scale=g.abs().max().float()/(448*6))
 return [a.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes() for a in (q.qdata,q.scale,q.per_tensor_scale)]
print('state tokens layout level bytes zip_bytes saved_pct encode_s decode_s',flush=True)
torch.manual_seed(42)
jobs=[]
with ThreadPoolExecutor(3) as pool:
 for state in ['pretrained','random']:
    m=(GPT2LMHeadModel.from_pretrained(path) if state=='pretrained' else GPT2LMHeadModel(GPT2Config.from_pretrained(path))).cuda().eval()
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
        blocks=torch.nn.functional.pad(g,(0,-g.numel()%2048)).view(-1,16,128)
        ix=blocks.float().square().sum(-1).topk(8,dim=1).indices
        vals=blocks.gather(1,ix.unsqueeze(-1).expand(-1,-1,128))
        jobs.append(pool.submit(test,(state,i*256,'sparse50'),pack(vals)+[ix.byte().cpu().numpy().tobytes()]))
        if state=='pretrained':
            jobs.append(pool.submit(test,(state,i*256,'values_only'),parts[:1]))
            jobs.append(pool.submit(test,(state,i*256,'scales_only'),parts[1:]))
for j in jobs:j.result()
