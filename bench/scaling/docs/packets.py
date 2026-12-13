import torch, numpy as np, sys
from transformers import AutoModelForCausalLM, AutoConfig
from tokenizers import Tokenizer
from worker import run as measure

torch.set_num_threads(3)
s = Tokenizer.from_file("edu4096.json").decode(np.load("train.npy")[:300000].tolist())
for tag in sys.argv[1:]:
    torch.manual_seed(42)
    path = "./" + ("k2" if tag == "k2" else "gpt")
    x = torch.tensor(
        Tokenizer.from_file(path + "/tokenizer.json").encode(s).ids[: 257 * 256],
        device="cuda",
    ).view(4, 64, 257)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cfg.dtype = torch.float32
    m = (
        (
            AutoModelForCausalLM.from_config(cfg)
            if tag == "random"
            else AutoModelForCausalLM.from_pretrained(
                path, config=cfg, trust_remote_code=True, dtype=torch.float32
            )
        )
        .float()
        .cuda()
        .eval()
    )
    print(tag, m.num_parameters(), flush=True)
    snap = {i: [] for i in [1, 16, 64]}
    for j, group in enumerate(x):
        m.zero_grad(set_to_none=True)
        for i, b in enumerate(group.split(1), 1):
            with torch.autocast("cuda", torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(
                    m(b[:, :-1], use_cache=False).logits.flatten(0, 1),
                    b[:, 1:].flatten(),
                )
            loss.backward()
            if i in snap:
                snap[i].append(
                    torch.cat(
                        [
                            (p.grad.detach().flatten() / i).bfloat16().cpu()
                            for p in m.parameters()
                        ]
                    )
                )
                print(tag, j, i, loss.item(), flush=True)
    del m, loss
    torch.cuda.empty_cache()
    measure(tag, snap)
    del snap
