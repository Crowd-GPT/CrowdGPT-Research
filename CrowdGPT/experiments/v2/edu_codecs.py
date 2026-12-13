from pathlib import Path
import io,zipfile,zstandard as zs,zpaq,py7zr,time,sys,statistics
from py7zr.io import BytesIOFactory
def run(x,c):
 t=time.perf_counter
 start=t()
 if c.startswith('zstd'):
    y=zs.ZstdCompressor(level=int(c[4:])).compress(x)
    mid=t()
    out=zs.ZstdDecompressor().decompress(y)
 elif c.startswith('zpaq'):
    y=zpaq.compress(x,level=int(c[-1]),threads=1)
    mid=t()
    out=zpaq.decompress(y,threads=1)
 elif c.startswith('zip'):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=int(c[-1])) as z:z.writestr('g',x)
    y=b.getvalue()
    mid=t()
    with zipfile.ZipFile(b) as z:out=z.read('g')
 else:
    b=io.BytesIO()
    with py7zr.SevenZipFile(b,'w',filters=[dict(id=py7zr.FILTER_LZMA2,preset=int(c[-1]))]) as z:z.writestr(x,'g')
    y=b.getvalue()
    mid=t()
    f=BytesIOFactory(len(x)+1)
    b.seek(0)
    with py7zr.SevenZipFile(b,'r') as z:z.extractall(factory=f)
    a=f.get('g');a.seek(0);out=a.read()
 end=t()
 assert x==out
 return len(y),mid-start,end-mid
print('packet codec bytes sent saved_pct encode_s decode_s break_even_Mbps net10_s net100_s net1000_s',flush=True)
for p in sorted(Path(sys.argv[1]).glob('*_*_*')):
 if p.suffix:continue
 x=p.read_bytes()
 sample=sys.argv[2]=='sample'
 if sample:
    if '4096' not in p.name:continue
    x=b''.join(x[i*len(x)//32:i*len(x)//32+65536] for i in range(32))
 for c in ('zip1 zip6 zstd1 zstd3 zstd9 7z1 7z6 zpaq1 zpaq3 zpaq5' if sample else 'zstd1 zstd3').split():
    n,e,d=map(statistics.median,zip(*(run(x,c) for _ in range(1 if sample else 3))))
    mb=(len(x)-n)*8e-6
    print(p.name,c,len(x),n,round(100*(1-n/len(x)),3),round(e,6),round(d,6),round(mb/(e+d),2),*[round(mb/r-e-d,5) for r in [10,100,1000]],flush=True)
