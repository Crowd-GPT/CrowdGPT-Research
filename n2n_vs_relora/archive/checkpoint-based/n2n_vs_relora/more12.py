import pyarrow.parquet as pq
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
tokenizer_path = Path(__file__).resolve().parents[3] / 'tokenizer.json'
tok = Tokenizer.from_file(str(tokenizer_path))
b=next(pq.ParquetFile('data.parquet').iter_batches(batch_size=10240,columns=['text']))
with open('more12.bin','wb') as out:
    for enc in tok.encode_batch(b.column(0).slice(8192,2048).to_pylist()):
        np.asarray(enc.ids+[0],dtype='<u2').tofile(out)
print(out.name)
