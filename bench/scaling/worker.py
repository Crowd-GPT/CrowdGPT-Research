import torch, csv, time, zstandard as zs


def run(tag, snap):
    enc = zs.ZstdCompressor(level=1)
    dec = zs.ZstdDecompressor()
    with open(tag + ".csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            "model tokens keep16 round raw compressed encode decode residual_over_input".split()
        )
        for n, seq in snap.items():
            for base in ([8, 4, 2, 1] if tag == "refresh" else [16, 8, 4, 2, 1]):
                r = 0
                for j, g in enumerate(seq, 1):
                    k = 16 if tag == "refresh" and j == 4 else base
                    if j == 1:
                        r = torch.zeros(g.numel() + (-g.numel() % 2048), device="cuda")
                    a = r
                    a[: g.numel()].add_(g.cuda())
                    assert torch.isfinite(a.max())
                    scale = torch.maximum(a.max(), -a.min()).bfloat16().float() / (
                        448 * 6
                    )
                    parts = [[], [], []]
                    norm = a.norm()
                    for block in a.split(2**23):
                        from torchao.prototype.mx_formats.nvfp4_tensor import (
                            NVFP4Tensor,
                        )

                        b = block.view(-1, 16, 128)
                        if k < 16:
                            ix = b.square().sum(-1).topk(k, 1).indices
                            v = b.gather(1, ix[..., None].expand(-1, -1, 128))
                            parts[2].append(ix.byte().cpu().numpy().tobytes())
                        else:
                            v = b
                        q = NVFP4Tensor.to_nvfp4(
                            v.bfloat16().view(-1, 128), per_tensor_scale=scale
                        )
                        for p, t in zip(parts, [q.qdata, q.scale]):
                            p.append(
                                t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                            )
                        d = q.dequantize(torch.bfloat16).view_as(v).float()
                        if k < 16:
                            b.scatter_add_(1, ix[..., None].expand_as(v), -d)
                        else:
                            b.sub_(d)
                    r = a
                    raw = b"".join(
                        parts[0] + parts[1] + [scale.cpu().numpy().tobytes()] + parts[2]
                    )
                    t = time.perf_counter()
                    z = enc.compress(raw)
                    u = time.perf_counter()
                    out = dec.decompress(z)
                    end = time.perf_counter()
                    assert raw == out
                    w.writerow(
                        [
                            tag,
                            n * 256,
                            base,
                            j,
                            len(raw),
                            len(z),
                            u - t,
                            end - u,
                            (r.norm() / norm).item(),
                        ]
                    )
                    f.flush()
                    del raw, z, out, parts
    if tag == "k2":
        del r, a, block, b, v
        run("refresh", {64: snap[64]})
