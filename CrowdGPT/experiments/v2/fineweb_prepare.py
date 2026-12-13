import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer

# FineWeb-Edu sample/10BT/000_00000.parquet
docs = (
    pq.ParquetFile(sys.argv[1])
    .read_row_groups([0, 1, 2], columns=["text"])[0]
    .to_pylist()
)
assert len(set(docs)) == 3000
tok = ByteLevelBPETokenizer()
tok.train_from_iterator(docs[:2800], vocab_size=4096, special_tokens=["<|endoftext|>"])
assert tok.get_vocab_size() == 4096
tok.save("edu4096.json")
for name, texts in [("train", docs[:2800]), ("val", docs[2800:])]:
    ids = np.concatenate([e.ids + [0] for e in tok.encode_batch(texts)]).astype(
        "uint16"
    )
    print(name, len(ids))
    np.save(name, ids)
