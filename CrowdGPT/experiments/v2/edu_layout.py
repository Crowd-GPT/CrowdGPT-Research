import ctypes as ct,sys,time,statistics as st,zstandard as z
from pathlib import Path
lib=ct.CDLL(sys.argv[2])
def apply(buf,mode,undo):
 ptr=ct.addressof(ct.c_char.from_buffer(buf))
 if 'index' in mode:lib.indices(ct.c_void_p(ptr+n+n//8+4),ct.c_size_t(n//64),undo)
 if 'delta' in mode:lib.delta(ct.c_void_p(ptr+n),ct.c_size_t(n//8),undo)
 if mode.startswith(('sign','plane')):lib.transform(ct.c_void_p(ptr),ct.c_size_t(n),1 if mode.startswith('sign') else 2,undo)
def trial(mode):
 t=time.perf_counter
 a=t()
 if mode!='plain':apply(work,mode,0)
 b=t()
 msg=z.ZstdCompressor(level=1).compress(memoryview(work)[:-n//128] if 'index' in mode else work)
 c=t()
 out=z.ZstdDecompressor().decompress(msg)
 d=t()
 if mode!='plain':
    out=bytearray(out)
    if 'index' in mode:out.extend(bytes(n//128))
    apply(out,mode,1)
 e=t()
 assert out==raw
 return len(msg),b-a,c-b,d-c,e-d,e-a
print('packet mode bytes prep_s encode_s decode_s restore_s cpu_s gain10_s gain100_s gain1000_s',flush=True)
for p in sorted(Path(sys.argv[1]).glob('*_4096_*')):
 if 'scales' in p.name:continue
 raw=p.read_bytes()
 n=(len(raw)-4)*8//9 if p.name.endswith('dense') else (len(raw)-4)//584*512
 assert n%8==0 and len(raw)==n+n//8+4+(n//64 if 'sparse' in p.name else 0)
 modes=['plain','delta','sign','plane','sign_delta','plane_delta']
 if 'sparse' in p.name:modes+=['index','plane_index']
 if 'extra' in sys.argv:
    if 'sparse' not in p.name:continue
    modes=['plain','index','plane_index']
 for mode in modes:
    rows=[]
    for _ in range(3):
        work=bytearray(raw)
        rows.append(trial(mode))
    size,*times=map(st.median,zip(*rows))
    if mode=='plain':base,elapsed=size,times[-1]
    print(p.name,mode,size,*[round(t,6) for t in times],*[round((base-size)*8e-6/r+elapsed-times[-1],6) for r in [10,100,1000]],flush=True)
    del work
