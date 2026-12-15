from pathlib import Path
import hashlib
import subprocess
import pyarrow.parquet as pq
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

path = Path('data.parquet')
url = 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet'
if not path.exists():
    subprocess.run(['curl','-fsSL',url,'-o',str(path)],check=True)
with path.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == 'b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871'
docs = next(pq.ParquetFile(path).iter_batches(batch_size=8192, columns=['text'])).column(0).to_pylist()
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(docs[256:1280], trainers.BpeTrainer(vocab_size=4096, special_tokens=['<|endoftext|>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
assert tok.get_vocab_size()==4096
tok.save('tokenizer.json')
for name, texts in [('val', docs[:256]), ('train',docs[256:])]:
    with open(name+'.bin','wb') as f:
        for i in range(0,len(texts),128):
            for enc in tok.encode_batch(texts[i:i+128]):
                np.asarray(enc.ids+[0],dtype='<u2').tofile(f)
        print(name,f.tell()//2)
