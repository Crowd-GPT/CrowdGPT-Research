from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
import csv, math, os
from strategy import plans

for f, s in [("R", ""), ("B", "-Bold"), ("M", "Mono")]:
    fm.registerFont(
        TTFont(f, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + s + ".ttf")
    )
navy = "#112C42"
ink = "#233F50"
teal = "#00776F"
mut = "#4C6576"
pale = "#E6F5F2"
gold = "#FFCB79"


def rect(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, 842 - y - h, w, h, stroke=0, fill=1)


def txt(x, y, s, z=10, f="R", col=ink):
    c.setFillColor(HexColor(col))
    c.setFont(f, z)
    c.drawString(x, 842 - y, str(s))


def wrap(s, w, z, f):
    a = [""]
    for t in s.split():
        if fm.stringWidth((a[-1] + " " + t).strip(), f, z) > w:
            a.append("")
        a[-1] = (a[-1] + " " + t).strip()
    return a


def lines(s, x=42, w=511, z=10.5, f="R", col=ink):
    global y
    for l in wrap(s, w, z, f):
        assert fm.stringWidth(l, f, z) <= w + 1, l
        txt(x, y, l, z, f, col)
        y += z * 1.46


def para(s):
    global y
    lines(s)
    y += 8


def head(s):
    global y
    y += 6
    txt(42, y, s, 13, "B", teal)
    y += 21


def note(s):
    global y
    h = len(wrap(s, 481, 10, "B")) * 14.6 + 18
    rect(42, y - 10, 511, h, pale)
    rect(42, y - 10, 3, h, teal)
    y += 6
    lines(s, 56, 481, 10, "B", navy)
    y += 17


def code(s):
    global y
    ls = s.split("\n")
    rect(42, y - 12, 511, len(ls) * 14 + 14, navy)
    y += 3
    for l in ls:
        assert len(l) < 94, l
        txt(52, y, l, 8.7, "M", "#FFFFFF")
        y += 14
    y += 15


def table(header, rows, widths=None):
    global y
    rows = [header.split("|")] + list(rows)
    widths = widths or [1] * len(rows[0])
    for i, r in enumerate(rows):
        x = 42
        rect(x, y - 11, 511, 23, navy if not i else ("#EEF3F6" if i % 2 else "#F8FAFB"))
        for j, t in enumerate(r):
            w = 511 * widths[j] / sum(widths)
            f = "B" if not i or not j else "R"
            z = 8.9
            while fm.stringWidth(str(t), f, z) > w - 10:
                z -= 0.2
            assert z > 6, (t, z)
            txt(x + 5, y + 4, t, z, f, "#FFFFFF" if i == 0 else ink)
            x += w
        y += 23
    y += 11


def end():
    if num:
        print(num, round(y))
        assert y < 789, (num, y)
        c.showPage()


def page(tag, title, sub):
    global y, num
    end()
    num += 1
    c.bookmarkPage("p" + str(num))
    c.addOutlineEntry(title, "p" + str(num))
    rect(0, 0, 595, 6, teal)
    txt(42, 35, "CROWDGPT     /     " + volume, 9, "B", teal)
    txt(421, 35, tag, 8.6, "B", mut)
    z = min(22, 510 / fm.stringWidth(title, "B", 1))
    txt(42, 76, title, z, "B", navy)
    y = 102
    lines(sub, z=11, col=mut)
    y += 15
    rect(42, 798, 511, 1, "#C7D6DB")
    txt(
        42,
        816,
        "DISTRIBUTED TRAINING    /    RESEARCH EDITION    •    DEC 2026",
        8,
        "B",
        mut,
    )
    txt(501, 816, f"{vol}    /    {num:02}", 9, "B", teal)


def start(v, title, desc, topics):
    global c, num, volume, vol, y
    vol = v
    num = 0
    volume = "SYSTEM DESIGN" if v == "01" else "EXPERIMENT PLAN"
    c = Canvas(
        "CrowdGPT_" + ("System_Design" if v == "01" else "Experiment_Plan") + ".pdf",
        pagesize=(595, 842),
    )
    c.setTitle("CrowdGPT | " + title)
    c.setAuthor("CrowdGPT benchmark study")
    page("VOLUME   " + v, title, desc)
    rect(42, y - 4, 511, 132, navy)
    txt(58, y + 21, "1B", 23, "B", gold)
    txt(183, y + 21, "3B", 23, "B", gold)
    txt(308, y + 21, "7B", 23, "B", gold)
    txt(433, y + 21, "32B", 23, "B", gold)
    for j, p in enumerate(plans):
        x = 58 + j * 125
        txt(x, y + 50, format(plans[p][0], ",") + " workers", 10, "B", "#FFFFFF")
        txt(x, y + 71, f"{p*100:,}B tokens", 9, "R", "#D8E9EB")
        txt(
            x,
            y + 104,
            (
                f"{float(get(p)['bf16']):.1f} days"
                if v == "01"
                else ["Calibration", "Transfer", "Validation", "Scale test"][j]
            ),
            12,
            "B",
            "#FFFFFF",
        )
    y += 157
    para(
        "The four sizes are nominal dense parameter budgets. Each worker count is a proposed starting point. All time estimates assume uninterrupted service. No model at these four sizes was trained to convergence for this study."
    )
    head("Reading order")
    for n, t in topics:
        txt(42, y, n, 10, "B", teal)
        txt(120, y, t, 10, "R", ink)
        y += 26
    y += 12
    note(
        "The cover times use full BF16 downloads and 1,000 optimizer updates. A second scenario uses dense NVFP4 deltas. Neither download receives lossless compression."
        if v == "01"
        else "Primary decision metric: elapsed time to a predeclared validation loss. Throughput, update count and total traffic are separate outcomes. The proposed tests have not been run."
    )


def finish():
    end()
    c.save()


data = list(csv.DictReader(open("plans.csv")))


def get(p, n=None, s=1000, m="k2"):
    return next(
        r
        for r in data
        if int(r["P"]) == p
        and int(r["N"]) == (n or plans[p][0])
        and int(r["S"]) == s
        and r["proxy"] == m
    )


def a(r, k):
    return f"{float(r[k]):,.2f}"


start(
    "01",
    "A training system for four model sizes",
    "A reproducible capacity study for sparse error feedback, trusted aggregation and asymmetric residential links.",
    [
        ("02–03", "Decision table and deployment boundaries"),
        ("04–05", "1B   /   calibration and the cost of adding workers"),
        ("06–07", "3B   /   first two-tier rollout"),
        ("08–09", "7B   /   regional aggregation and recovery"),
        ("10–11", "32B   /   bandwidth and verification budgets"),
        ("12–15", "Round protocol, codecs, residuals and audits"),
        ("16–19", "Time equations, reproduction and acceptance checks"),
    ],
)
page(
    "DECISIONS",
    "Choose a starting configuration",
    "All four designs use 100 tokens per nominal parameter. The 1,000-update case is a throughput stress test. Keep the 10,000-update comparison in the budget.",
)
table(
    "Model|Workers|Relays|Batch (M)|BF16 days|NVFP4 days",
    [
        [
            f"{p}B",
            f"{n:,}",
            sum(map(int, get(p)["tiers"].split("/"))),
            p * 100,
            a(get(p), "bf16"),
            a(get(p), "days"),
        ]
        for p, (n, _) in plans.items()
    ],
)
head("What changes between sizes")
para(
    "Keep 1B at 50% upload density to isolate transport errors. Use 3B to test a transition to 25% after 30% of updates. Shorten that initial phase to 20% at 7B and 10% at 32B. These are design choices for controlled comparisons. No validation-loss result establishes an optimal switch point."
)
table(
    "Model|10k batch (M)|BF16 days|NVFP4 days|BF16 traffic (PB)",
    [
        [f"{p}B", p * 10, *[a(get(p, s=10000), k) for k in ["bf16", "days", "PB16"]]]
        for p in plans
    ],
)
head("How to read the numbers")
para(
    "The BF16 scenario sends two bytes per parameter after every update. The NVFP4 scenario sends 0.5625 bytes per parameter including block scales. NVFP4 changes the reconstructed weights. The simulator charges both scenarios the same training FLOPs and uses the same gradient proxy."
)
para(
    "A day is 86,400 seconds. GB, TB and PB are decimal. Total traffic sums both directions across every link once, including replication at each relay. The forecasts exclude validation, checkpoint I/O, outages and verifier queues."
)
note(
    "Use these estimates to size a pilot. Reserve a full run only after a quality-matched batch sweep and a measured end-to-end network trial."
)
page(
    "ASSUMPTIONS",
    "What was tested and what was modeled",
    "The evidence has three different scopes. Reproducing one does not establish the others.",
)
head("Measured on one RTX 3060")
para(
    "GPT-2 pretrained and seed-42 random weights, each with 124,439,808 parameters, and pretrained K2-Horizon with 1,078,285,824 parameters supplied gradients. There were four successive batches per setting, with weights frozen. All 196 compressed frames decoded byte for byte. NVFP4 itself remains lossy."
)
head("Projected from the packet measurements")
para(
    "A trial draws a static heterogeneous fleet. Download rates range from 100 to 2,000 Mbps and uploads are one third of downloads. Independent sustained compute rates range from 25 to 200 TFLOP/s. The truncated Pareto exponents are 1.60 and 1.15 respectively. The coordinator waits for every worker."
)
para(
    "Use 16 children per trusted relay and at most 16 top relays per root. Provision each relay for 10 Gbps and the root for 25 Gbps in each direction. The server must also sustain concurrent decode, aggregation and broadcast. Those service rates are assumptions awaiting measurement."
)
head("Proposed outside the simulator")
para(
    "ACK handling, random audits, recovery, clipping and the density switches are engineering proposals. Only the byte and time consequences of the scheduled density changes enter the estimates. The simulation prices no VRAM limit, offload penalty, server compute, worker dropout or overlap."
)
head("Token budget convention")
para(
    "The working convention is five times an approximate 20-token-per-parameter reference. With P parameters, D = 100P and nominal training work is 6PD = 600P² FLOPs. This convention does not predict a critical batch or guarantee a target loss."
)
note(
    "Reference for the budget convention: Hoffmann et al., Training Compute-Optimal Large Language Models (2022), arXiv 2203.15556. All performance numbers here come from the local benchmark or the stated model."
)
specific = [
    (
        "Calibrate the worker path",
        "A single relay tier makes it possible to compare raw worker packets with the exact aggregate entering the root. Start with 16 workers under one relay. Add the other 15 groups only after a duplicate packet and a dropped ACK both leave the reference sum unchanged.",
        "Keep half the blocks for the entire test. Random GPT-2 retained 47.0% of the input norm at this density versus 68.7% at quarter density. This is a reason to measure initialization separately. It does not predict the 1B loss.",
        "At 256 workers, compare 50% with a fixed 25% branch and identical seeds. Check whether the saved uplink seconds survive the extra updates needed to reach the same loss.",
    ),
    (
        "Introduce a second relay tier",
        "Place 16 leaf relays under each of two regional relays. Record the accepted token count at each boundary. Lose one leaf after staging its packet and verify that the regional relay does not count its replacement twice.",
        "Hold 50% for 300 updates to establish a residual baseline. At update 301 retain four blocks per group. Compare against a branch that retains eight throughout. Keep the relay at eight to isolate worker sparsification.",
        "Replay the same 512-worker assignment with relay FP32 pass-through, then NVFP4 with and without relay feedback. Attribute any drift to the first tier where reconstruction diverges.",
    ),
    (
        "Exercise regional recovery",
        "Give each of four regions 16 leaf relays. Cache the last two committed versions locally and place older checkpoint references in durable storage. Simulate a regional restart between updates 199 and 200 before switching density.",
        "Use 200 initial half-density steps. Fork the comparison from a consistent snapshot containing the worker and relay residuals. Extend the half-density branch if the paired quality check fails.",
        "Run the 512 and 2,048 worker controls with the same global token budget. Report network time and aggregate worker-hours together. Increasing fleet size can lower days while increasing total resource use.",
    ),
    (
        "Control replicated traffic",
        "Assign 16 leaf relays to each of 16 regions. Each region then serves 256 workers. Verify bidirectional root capacity with all regions active. Place the audit pool near the model cache so that each audit avoids a separate full-model download.",
        "Price 100 half-density steps and 900 later steps, subject to dense refresh overrides. Validate the switch with a small token tranche before a long allocation. Keep a 50% fallback if quarter-density residuals accumulate or validation stalls.",
        "Measure local storage and offload stalls first. A single FP32 residual is 128 GB per worker before staging an update. A full BF16 replica adds 64 GB. These costs can dominate a residential deployment even at high link speeds.",
    ),
]
for j, (p, (n, pct)) in enumerate(plans.items()):
    r = get(p)
    tag = f"{p}B    /    CONFIGURATION"
    title, action, why, test = specific[j]
    page(
        tag,
        f"{p}B   |   " + title,
        f"{100*p:,} billion training tokens   •   {600*(p*1e9)**2:.3e} nominal FLOPs   •   {n:,} active workers",
    )
    tiers = list(map(int, r["tiers"].split("/")))
    boxes = (
        [("Workers", n), ("Leaf relays", tiers[0])]
        + ([("Regional", tiers[1])] if len(tiers) > 1 else [])
        + [("Root", 1)]
    )
    for t, (label, count) in enumerate(boxes):
        w = 512 / len(boxes)
        x = 42 + t * w
        rect(x, y - 6, w - 8, 55, navy if t == len(boxes) - 1 else teal)
        txt(x + 9, y + 13, label, 9, "B", "#FFFFFF")
        txt(x + 9, y + 36, f"{count:,}", 15, "B", "#FFFFFF")
    y += 72
    para(action)
    table(
        "Setting|Value at 1,000 updates|Implementation detail",
        [
            ["Global batch", f"{p*100:,}M tokens", "Count prediction targets only"],
            [
                "Mean local batch",
                f"{float(r['local']):,.1f} tokens",
                "Allocate by sustained throughput",
            ],
            ["Initial phase", f"Updates 1–{pct*10:,}", "Top 8 of 16 blocks"],
            [
                "Later phase",
                ("No switch" if p == 1 else f"Updates {pct*10+1:,}–1,000"),
                ("Hold 8 of 16" if p == 1 else "Top 4 of 16 blocks"),
            ],
            ["Refresh", "Every 48th update", "All blocks, including relay links"],
            [
                "Actual counts",
                f"{r['half']} / {r['quarter']} / {r['dense']}",
                "Half / quarter / dense updates",
            ],
        ],
        [1, 1.16, 1.53],
    )
    head("Why this schedule")
    para(why)
    head("First deployment test")
    para(test)
    note(
        f"Plan for {a(r,'bf16')} days with BF16 downloads or {a(r,'days')} days with NVFP4 at 1,000 updates. Both estimates assume the proposed schedule completes without a fallback."
    )
    page(
        f"{p}B    /    CAPACITY",
        f"{p}B   |   Time and traffic budget",
        "Median days over 128 fleets. The P90 column covers fleet composition for NVFP4 only. It does not model real-world downtime.",
    )
    table(
        "Updates|Batch (M)|BF16 days|NVFP4 days|P90 days|NVFP4 PB",
        [
            [
                f"{s:,}",
                f"{p*100000/s:g}",
                *[a(get(p, s=s), k) for k in ["bf16", "days", "p90", "PB"]],
            ]
            for s in (1000, 2500, 5000, 10000)
        ],
    )
    head("Worker count sensitivity at 1,000 updates")
    table(
        "Workers|Compute d|Upload d|NV down d|NV total d|BF16 total d",
        [
            [
                f"{nn:,}",
                *[a(get(p, nn), k) for k in ["compute", "up", "down", "days", "bf16"]],
            ]
            for nn in (n // 4, n // 2, n, n * 2, n * 4)
        ],
    )
    para(
        f"At {n:,} workers, codec time adds {float(r['cpu'])*24:.2f} hours over the run. Median compute utilization under NVFP4 is {float(r['eff']):.1f}%. The mean elapsed time per update in the median BF16 run is {float(r['bf16'])*86.4:.1f} seconds. Component medians may not sum to the median total."
    )
    head("Traffic and memory at the selected count")
    para(
        f"Mean worker upload is {float(r['workerGB']):.3f} GB per update. A worker receives {2*p:g} GB of BF16 or {p*.5625:g} GB of NVFP4 per update. Over 1,000 updates the fleet transfers {a(r,'PB16')} PB or {a(r,'PB')} PB, respectively. Root traffic alone is {a(r,'rootTB')} TB under NVFP4."
    )
    para(
        f"Allow {4*p} GB per FP32 residual at each worker and relay. At a 1% audit rate expect {n*.01:.2f} selected submissions per update. A first-order compute budget is {math.ceil(n*.01*56.5/200)} dedicated 200 TFLOP/s verifier GPUs on average. Burst capacity requires a queue test."
    )
    note(
        f"Proxy sensitivity, NVFP4 days: K2 {a(r,'days')}, pretrained GPT-2 {a(get(p,m='gpt'),'days')}, random GPT-2 {a(get(p,m='random'),'days')}. Only measured codec inputs change. These values do not bound convergence risk."
    )
    for i, (key, word, color) in enumerate(
        [
            ("compute", "Compute", navy),
            ("up", "Upload", teal),
            ("down", "Download", "#DA8C30"),
            ("cpu", "Zstd", "#A35C80"),
        ]
    ):
        rect(42 + 115 * i, y, 9, 9, color)
        txt(56 + 115 * i, y + 8, word, 8, "B", mut)
    width = (
        float(r["compute"])
        + float(r["up"])
        + float(r["down"]) * 2 / 0.5625
        + float(r["cpu"])
    )
    for i, label in enumerate(["BF16", "NVFP4"]):
        x = 96
        txt(42, y + 28 + i * 18, label, 8, "B")
        for key, col in [
            ("compute", navy),
            ("up", teal),
            ("down", "#DA8C30"),
            ("cpu", "#A35C80"),
        ]:
            w = (
                450
                * float(r[key])
                * (2 / 0.5625 if i == 0 and key == "down" else 1)
                / width
            )
            rect(x, y + 19 + i * 18, w, 11, col)
            x += w
    y += 55
page(
    "PROTOCOL",
    "One synchronous update",
    "Proposed implementation contract. The simulation assumes all assigned work arrives. The checks below specify how a real pilot should handle exceptions.",
)
head("01   Freeze the work manifest")
para(
    "The root publishes model and optimizer versions, round ID, sequence length, tokenizer hash, data permutation seed, clipping policy and per-worker token quotas. For global budget B, assign b_i = B R_i / sum(R), where R_i is measured sustained throughput. Round down to whole windows, distribute remaining windows by largest remainder, and mask the final partial window. Break ties by worker ID."
)
head("02   Accumulate and stage")
para(
    "Read disjoint token ranges. Sum gradients of token losses in FP32 and divide once by the number of valid targets. Keep dropout seeds and masks for replay. Apply the contribution weight once at the worker. A relay sums accepted decoded contributions in stable ID order and applies its own error feedback."
)
code(
    "a_i = valid_tokens_i / global_valid_tokens\nx_i = a_i * clip(local_mean_gradient_i, C) + committed_residual_i\nq_i = decode(pack(x_i, density))\npending_residual_i = x_i - q_i\nx_relay = sum(q_child) + committed_residual_relay"
)
head("03   Commit one version")
para(
    "After validating the complete manifest, the root clips the global aggregate and updates the FP32 master once. Send the same serialized weights or delta to every child. Relays cache and forward the original bytes. Only a committed ACK moves the worker or relay from its previous residual to the staged one."
)
head("04   Resolve a lost response")
para(
    "Key the ledger by round, task, version and generation. A retry returns the same decision. Reassign rejected work on the same version. Discard rejected pending state. If the client missed deltas, replay a contiguous chain or send a full snapshot before accepting new work."
)
note(
    "A worker receives the latest committed version available at reply time. The ACK identifies its original contribution independently. Stale gradients are excluded from this synchronized baseline."
)
page(
    "PACKET FORMAT",
    "Recreate the gradient measurements",
    "Full-frame lossless compression follows the lossy NVFP4 transform. The savings below are relative to the already packed packet.",
)
head("Input and accumulation")
para(
    "Decode the first 300,000 FineWeb-Edu pilot token IDs using edu4096.json. Retokenize for each model and take 65,792 IDs. Form four groups of 64 disjoint sequences of 257 IDs. Predict the last 256 from the first 256. In each group snapshot mean gradients after 1, 16 and 64 sequences. Reset gradients between groups. Use eval mode with autograd and CUDA BF16 autocast."
)
head("Packing order")
para(
    "Flatten parameters in model order. Add the BF16-rounded local gradient to FP32 feedback. Pad to a multiple of 2,048. Rank 16 blocks of 128 values by squared norm within each group. Store k selected blocks in top-k order. Use the BF16-rounded global absolute maximum divided by 2,688 as the tensor scale. Quantize using torchao NVFP4 and reconstruct in BF16."
)
para(
    "Concatenate packed values, scale bytes, four tensor-scale bytes and one byte per retained block index when sparse. Compress the whole buffer once with Zstandard level 1. Assert exact decoded bytes. Use the decoded numerical values to update feedback."
)
table(
    "Tokens|Density|GPT-2|Random|K2|K2 CPU s/GB",
    [
        [
            f"{t:,}",
            f"{d}%",
            *[
                f"{float(next(r for r in csv.DictReader(open('measured.csv')) if r['model']==m and int(r['tokens'])==t and float(r['density_pct'])==d)[key]):.2f}"
                + ("%" if key == "ef_saved_pct" else "")
                for m, key in [
                    ("gpt", "ef_saved_pct"),
                    ("random", "ef_saved_pct"),
                    ("k2", "ef_saved_pct"),
                    ("k2", "ef_cpu_s_GB"),
                ]
            ],
        ]
        for t in [256, 4096, 16384]
        for d in [50, 25]
    ],
)
note(
    "Savings average rounds 2–4. CPU time is the median encode plus decode cost per decimal GB. A single first round with an empty residual overstates some savings."
)
page(
    "ERROR FEEDBACK",
    "Refresh without clearing feedback",
    "A dense transmission replaces the scheduled sparse packet every 48th step on both worker and relay links. No extra FP32 packet is required in this policy.",
)
head("Matched K2 experiment")
para(
    "For each density, replay the first three 16,384-token gradients with identical inputs and residuals. On round four, compare normal sparse packing with one dense NVFP4 packet. The ratio below is the norm of the outgoing residual divided by the norm of the input including prior feedback."
)
table(
    "Prior density|Stay sparse|Send dense|Dense frame (MB)",
    [
        ["50%", "29.57%", "7.30%", "509.71"],
        ["25%", "54.03%", "7.85%", "511.90"],
        ["12.5%", "68.68%", "8.08%", "512.94"],
        ["6.25%", "77.38%", "7.78%", "512.33"],
    ],
)
head("Operational rule")
para(
    "Keep the quantization remainder locally after the dense round. Preserve it when the next round returns to sparse mode. Track residual norm, input norm, age of unsent blocks and the contribution of every tier. A dense refresh is not an authenticated zero state. On replacement, explicitly record the generation change and lost residual norm."
)
head("Control comparison at 32B")
para(
    "At 4,096 workers, fixed 25% density and 1,000 updates, the NVFP4 projection takes 64.00 days without refresh, 64.67 days with dense replacement every 48 steps, and 71.64 days with extra FP32 residuals every 48 steps. The staged schedule on page 11 includes a half-density start and therefore differs."
)
note(
    "The four-round experiment establishes immediate residual reduction. It cannot establish the best period. Compare 24, 48, 96 and no refresh on held-out loss before choosing a production interval."
)
page(
    "TRUST & RECOVERY",
    "Audit random tensor locations",
    "A trusted relay samples after submission. An audit checks accounting at selected locations and independently replays the assigned gradient.",
)
head("Bind the worker before choosing locations")
para(
    "Hash each 2,048-value FP32 residual group in canonical little-endian order. Bind generation, version and group index into each leaf. Use distinct leaf and parent domain tags and a 32-byte digest. Record the new Merkle root, previous committed root, packet digest and authenticated task ID before drawing a private challenge. A retry keeps the original draw."
)
head("Open the challenged groups")
para(
    "Select 1% of accepted-format submissions independently. Sample 256 groups uniformly over all flattened groups, including unsent blocks. Add high-impact groups separately. Obtain old and new residual values and authentication paths. Check the last ACK and current submission roots before replaying the shard."
)
code(
    "expected = token_share * clip(replayed_mean, C) + opened_previous\nerror = expected - decoded_packet - opened_next\ncheck norm(error), selected ranks, scale policy and finite values"
)
para(
    "Calibrate numerical tolerances and ties across honest hardware first. Full gradient replay is usually needed even for a small opening. A local group cannot establish the global maximum. A valid root only binds the submitted history. Suspicious histories require independent replay from a trusted checkpoint."
)
table(
    "32B opening|Values + paths|What it can check",
    [
        ["256 scalars", "0.575 MB", "Coordinate accounting"],
        ["256 blocks", "0.721 MB", "Block accounting"],
        ["256 groups", "4.588 MB", "Within-group selection too"],
    ],
    [1, 1, 1.6],
)
para(
    "For a bad group fraction f, the conditional hit probability with replacement is 1 − (1 − f)^256. At f = 1%, this is 92.37%. With 1% audits and 100 independent bad submissions the ideal cumulative hit rate is 60.46%. A hit does not guarantee detection."
)
note(
    "At 4,096 workers the expected proof payload is 188 MB per update. Proof creation, network round trips and synchronous verification delays are excluded from the time tables."
)
page(
    "MODEL EQUATIONS",
    "From link rates to elapsed days",
    "Reproduce the time model with strategy.py. All transfers are synchronous and sequential. One trial uses the same workers for the entire run.",
)
head("Random populations")
code(
    "U ~ uniform[0,1)\nX = lo * (1 - U * (1 - (lo/hi)^alpha))^(-1/alpha)\nC = 600 * P^2 / (sum(worker_TFLOPS) * 10^12)"
)
para(
    "Use NumPy default_rng(42). For N in 8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 and 32768, draw a 128 by N download array and then a compute array. Do not skip smaller fleets when reproducing one row. Let v be the minimum download Mbps in a trial."
)
head("Network terms")
para(
    "Let p = P / 1e9, S = updates, H = relay tiers and K = top relays. For H above zero set L = 1.6(H − 1) + max(0.1, K/25) seconds per Gbit. Otherwise L = 0. At the given worker rates, the slowest worker determines the leaf phase for the selected large fleets. The idealized formula omits any extra leaf contention."
)
code(
    "W = sum(worker bytes per parameter across all steps, after Zstd)\nA = sum(relay bytes per parameter across all steps, without Zstd)\nT_up = 8p * (W * 3000/v + A * L)\nT_down = 8p * S * download_bytes_per_parameter * (1000/v + L)\nT = C + T_up + T_down + codec_seconds + S * (0.04 + 0.005H)"
)
para(
    "Sparse raw bytes per parameter equal (0.5625 + 1/128) times density. Dense frames use 0.5625. Multiply worker raw GB by measured seconds per GB for each density. Use one critical decoder path with sufficient parallelism. Interpolate measurements in log2 mean local tokens, clamping beyond 256 and 16,384."
)
note(
    "Median and P90 are computed after adding terms per fleet. Static-rate draws do not describe hourly variation, correlated congestion or a service-level guarantee."
)
page(
    "REPRODUCE  1 / 2",
    "Rebuild the projections on CPU",
    "Extract CrowdGPT_Reproduction.zip into an empty directory. Execute from that directory. The shipped CSVs are the canonical timing inputs.",
)
head("Minimal environment and commands")
code(
    "python3.12 -m venv .venv\nsource .venv/bin/activate\npython -m pip install numpy==2.5.5 matplotlib==3.11.2 reportlab==5.1.3\npython project.py\npython audit.py\npython verify_ef.py\npython strategy.py\npython charts.py\npython book.py"
)
para(
    "project.py writes measured.csv and 5,760 fixed-policy projection rows. strategy.py reads the rounded measurements and writes 576 staged cases to plans.csv. The tiny difference from unrounded inputs is intentional. The charts use fixed policies. book.py builds both English volumes and requires DejaVu Sans fonts in the Linux path specified at the top of the file."
)
head("Find one result without a spreadsheet")
code(
    "import csv\nrows = csv.DictReader(open('plans.csv'))\nr = next(r for r in rows if (r['P'],r['N'],r['S'],r['proxy']) ==\n         ('32','4096','1000','k2'))\nprint(r['tiers'], r['half'], r['quarter'], r['dense'])\nprint(round(float(r['bf16']), 2), round(float(r['days']), 2))"
)
para(
    "Expected values are 256/16, 98, 882, 20 and 117.85, 65.72 days. The tier string runs from the leaves to the root. The root itself is excluded. BF16 time and traffic are in bf16 and PB16. NVFP4 uses days and PB."
)
note(
    "Rebuild in a copy. The scripts overwrite generated CSV files. Preserve the original frame timings before rerunning GPU measurements."
)
page(
    "REPRODUCE  2 / 2",
    "Repeat the GPU packet benchmark",
    "This reproduces measurements on frozen weights. The archive includes the exact 300,000 pilot input IDs and BPE file used by the packet program.",
)
head("Prepare model assets")
para(
    "Use Python 3.12 with the versions listed in versions.txt. The original GPU was an RTX 3060 with 12 GB VRAM. K2 snapshots alone use about 26 GB host memory. Allow extra memory for copies and codec buffers. The original system had 128 GiB host memory. Model weights are external."
)
para(
    "Use fetch.py to obtain config, tokenizer and weights from openai-community/gpt2 and IFM/K2-Horizon-0.9B. K2 revision 6b4f28e81b8a77c8b44465a93a452eea198d4ceb uses a single shard renamed model.safetensors. Inspect the K2 Python modules before enabling local model execution. Check every digest against models.sha256."
)
code(
    "python fetch.py\nsha256sum -c models.sha256\npython packets.py gpt random\nPYTORCH_ALLOC_CONF=expandable_segments:True python packets.py k2\npython project.py && python verify_ef.py && python strategy.py"
)
head("Acceptance criteria")
para(
    "Expect 60 rows in each of gpt.csv, random.csv and k2.csv plus 16 in refresh.csv. The refresh file records the original k in keep16 even when the fourth frame uses all 16 blocks. Rounds 1–3 of each refresh branch must match the corresponding baseline. Check for finite gradients, exact byte round trips and positive CPU timings."
)
para(
    "Record CPU contention, GPU model, driver, software versions and median packet size. Timing varies across machines. Recalibrate locally instead of copying a measured CPU cost into a deployment with serial relay decoding."
)
note(
    "The archive reproduces the measured packet workflow and capacity model. It contains no production cluster runtime, trained 32B checkpoint or full pretraining corpus."
)
page(
    "IMPLEMENTATION",
    "Define a pilot model and sign-off criteria",
    "These optional decoder blueprints define a clean scaling experiment. They are newly proposed architectures. The capacity tables use nominal parameter counts.",
)
spec = [
    (1, 18, 2048, 5504),
    (3, 25, 3072, 8192),
    (7, 32, 4096, 11008),
    (32, 64, 6400, 17152),
]
table(
    "Target|Layers|Width|Heads|SwiGLU hidden|Approx. B",
    [
        [str(p) + "B", l, d, d // 128, f, f"{(32768*d+l*(4*d*d+3*d*f+2*d)+d)/1e9:.3f}"]
        for p, l, d, f in spec
    ],
)
para(
    "Use full multi-head causal attention, 128 dimensions per head, RMSNorm before each sublayer, epsilon 1e-5, a final norm, RoPE base 10,000, no biases, no dropout and tied 32,768-token embeddings. Count 32,768d + L(4d² + 3df + 2d) + d parameters. Choose a frozen 32k tokenizer for these pilots. The packet benchmark retains each original tokenizer."
)
head("Candidate training contract")
para(
    "Begin with 2,048-token windows and one sequence per microbatch. Use BF16 forward and backward, FP32 accumulation and FP32 master weights at the root. Start with AdamW, betas 0.9 and 0.95, epsilon 1e-8, weight decay 0.1 on matrices, global norm clip 1.0 and peak LR 0.0003. Warm up linearly for 5% of tokens then decay by cosine to 10% of peak. Tune before scaling."
)
para(
    "Publish a manifest of immutable shard hashes, tokenizer revision, document split, seed, initialization, parameter order and masking rules. Log actual token counts and repeat epochs only after the first full pass. Do not substitute repeated tokens for unique data without reporting both."
)
head("Before any fleet allocation")
para(
    "Require one deterministic ACK recovery test, a throughput trace, a replay calibration, held-out loss at matched tokens, and storage estimates for all states. Recompute the budget with measured effective FLOPs and the exact parameter count if the pilot architecture is adopted."
)
note(
    "Continue with Volume 02 for the proposed experiment matrix, stopping rules and a procedure for selecting a batch at matched quality."
)
finish()
start(
    "02",
    "Experiments before a full training run",
    "A decision plan for giant batches, multiple epochs, compression, hierarchical training and unannounced audits. All proposed thresholds are provisional.",
    [
        ("02", "Order of work and evidence already available"),
        ("03–05", "Batch scaling, repeated data and quality-matched selection"),
        ("06", "Pilot budgets by model size"),
        ("07–08", "Codec transfer and residual refresh"),
        ("09–10", "Tree aggregation, stale workers and network replay"),
        ("11–12", "Random audits and adversarial evaluation"),
        ("13–14", "Instrumentation, decision gates and run registry"),
    ],
)
page(
    "PRIORITIES",
    "Start with the batch question",
    "A model that processes its budget in 1,000 updates may not reach the desired loss. Determine the number of useful updates before provisioning thousands of workers.",
)
head("Existing evidence from the small pilot")
table(
    "Global tokens|Epochs at 192|Final CE|Step to 6.2|Projected seconds",
    [
        ["4,096", "1", "6.005", "128", "14.82"],
        ["32,768", "8", "5.538", "72", "11.56"],
        ["65,536", "16", "5.517", "72", "15.25"],
    ],
)
para(
    "These are two-seed averages for a 1.318M-parameter model with 16 logical workers. The old projection used homogeneous 40k tokens/s and symmetric 100 Mbps links. Runs reused the same 786,432-token subset. A lower final loss after more tokens does not establish higher token efficiency. The large-fleet forecasts use a different network model."
)
head("Execution order")
table(
    "Order|Question|Decision before proceeding",
    [
        ["P0", "Numerical replay", "Verify token counts and ACK state"],
        ["P1", "Batch and LR", "Identify a quality-matched batch range"],
        ["P1", "Long-horizon feedback", "Select density and refresh interval"],
        ["P2", "Relay and WAN trials", "Replace modeled phase times"],
        ["P2", "Audit calibration", "Bound false alarms and queue delay"],
        ["P3", "Scale transfer", "Promote one model size at a time"],
    ],
    [0.45, 1.18, 1.75],
)
para(
    "Run P0 on one machine. Use small proxies for the full factorial screen. Carry only paired finalists to 1B. Delay 32B allocation until the smaller pilots establish both a quality advantage and stable tail latency."
)
note(
    "Report failed targets explicitly. A fast run that never reaches the registered CE threshold cannot win time to target."
)
page(
    "E01    /    BATCH",
    "Find the useful batch range",
    "Primary hypothesis: the fastest configuration at a fixed token count can lose once the cost of reaching the same validation loss is included.",
)
head("Stage A   •   Dense reference")
para(
    "Use a 12-layer, width-768 decoder with 6 heads, FFN width 2,048 and the Volume 01 pilot conventions. Keep tokenizer, initial state, data order and validation documents fixed across paired arms. Run dense BF16 transport with no feedback on a local reference. Compare global tokens per update of 8,192, 32,768, 131,072 and 524,288."
)
table(
    "Tokens/update|Steps at 2^28 tokens|Steps at 2^30 tokens|Epochs at 2^30*",
    [[f"{2**i:,}", f"{2**(28-i):,}", f"{2**(30-i):,}", 4] for i in (13, 15, 17, 19)],
    [1, 1.2, 1.2, 1.1],
)
para(
    "*Four epochs apply only to the repeated-data arm with a 2^28-token pool. The main arm uses unique documents through 2^30 tokens. Precompute the ordered sequence list so changing the batch only changes update boundaries."
)
head("Stage B   •   Tune before ranking")
para(
    "For each batch test peak LR values 0.00010, 0.00030 and 0.00090. Screen on seed 0 for 2^28 tokens with a common full-horizon schedule. Restart the best setting and its nearest competitor from the same initialization on seeds 1, 2 and 3 for 2^30 tokens. Report screening compute independently."
)
para(
    "Warm up over 5% of the final token budget and use a token-indexed cosine schedule. Hold AdamW settings fixed. Repeat the best two batch sizes with the actual sparse worker codec to estimate interaction with error feedback."
)
note(
    "Dense screen: 12 short runs followed by 24 full runs. Retain the full LR curve. The optimum is unresolved if a boundary LR wins, so extend that side before promotion."
)
page(
    "E02    /    EPOCHS",
    "Separate more updates from more data",
    "Use matched token streams to distinguish the effects of batch, number of updates and repeated examples.",
)
table(
    "Control|Hold fixed|Allow to vary|Primary outcome",
    [
        ["Token matched", "2^30 tokens", "Updates", "CE per FLOP"],
        ["Update matched", "2,048 updates", "Tokens and epochs", "CE per step"],
        ["Time matched", "Reference runtime", "Tokens and updates", "CE at deadline"],
        ["Quality matched", "Reference CE", "All budgets", "Time to target"],
    ],
    [1, 1.08, 1.1, 1],
)
head("Repeated-data branch")
para(
    "Select two finalist batch sizes. For each, process 2^30 tokens from pools of 2^30, 2^29, 2^28 and 2^27 unique tokens. These yield 1, 2, 4 and 8 passes. Shuffle document order independently at each epoch using a recorded seed. Never reset optimizer state, schedules or residuals at an epoch boundary."
)
para(
    "Repeat the fixed-update experiment with a 2^27-token pool. At 524,288 tokens per update, 2,048 steps consume 2^30 tokens and eight passes. At 8,192 tokens per update the run consumes 2^24 tokens, or one eighth of a pass. Report partial passes precisely."
)
head("How to extend a giant-batch run")
code(
    "steps = ceil(total_target_tokens / global_batch)\nrequired_tokens = minimum_updates * global_batch\neffective_epochs = required_tokens / unique_training_tokens"
)
para(
    "For 32B at a 3.2B-token batch, increasing the target from 1,000 to 10,000 updates consumes 32T tokens. With a fixed 3.2T pool this is ten passes and ten times the nominal compute. At a fixed 3.2T budget, 10,000 updates require a 320M-token batch."
)
note(
    "Keep validation documents outside every training pool. Track training CE, held-out CE, their gap and unique-document coverage at every checkpoint."
)
page(
    "E03    /    ANALYSIS",
    "Estimate batch efficiency and its limits",
    "Use paired measurements at common targets. Estimate the critical batch separately for each model size and training stage.",
)
head("Freeze the targets before scoring")
para(
    "Use an independent seed-0 reference to register validation CE at 25%, 50% and 90% of its token budget. Evaluate every 1% of the token budget and at the final checkpoint. Use 2^20 fixed validation tokens for screening and a second unseen set for the final comparison. Report the first observed crossing and a confirmation on the next evaluation."
)
code(
    "S(B) = updates to the target at batch B\nD(B) = actual valid tokens consumed by that crossing\nstatistical efficiency = D(reference) / D(B)\nsystem efficiency = sustained tokens/s / (sum(R_i) / (6P))\ntime to target = sum(measured step durations, including stalls)"
)
head("Fit only if the data support it")
para(
    "As a diagnostic model, fit S(B) = a + b/B with nonnegative a and b to each target. The crossover B* = b/a is where the two terms are equal. At least three uncensored sizes are required. If a is near zero, the estimate lies outside the tested range, or residuals show systematic curvature, report a bracket and add intermediate batches."
)
para(
    "Resample seed pairs 2,000 times and repeat the fit. Publish individual points and the 2.5th and 97.5th percentiles. With three seeds the interval is exploratory. Confirm close decisions with five or more seeds. A missed target is right-censored at its budget. Report crossing counts and avoid extrapolating missing times."
)
head("Selection rule")
para(
    "Among arms reaching the target on every confirmation seed, prefer the smallest fleet within 5% of the fastest median time. Require final validation CE no worse than the reference by more than 0.02 nats per token. Record any failure of this provisional margin."
)
note(
    "Estimate the crossover again after introducing sparse feedback. Do not transfer a dense-only batch limit directly to the distributed system."
)
page(
    "E04    /    TRANSFER",
    "Promote one size at a time",
    "The first tranche is 1% of the nominal 100P budget. It measures feasibility and early instability. Long-horizon loss still requires a separate run.",
)
table(
    "Model|Workers|1% tokens|Batch A (M)|Batch B (M)|Batch C (M)",
    [
        [f"{p}B", f"{n:,}", f"{p}B", f"{p/10:g}", f"{p:g}", f"{p*10:g}"]
        for p, (n, _) in plans.items()
    ],
)
para(
    "For every row A, B and C give 10,000, 1,000 and 100 updates in the tranche. Round to complete sequences and account for the final mask. These are local calibration batches. They are smaller than the 1,000-update full-budget case. Add a separate short replay of the full-batch transport for timing only."
)
head("Reference cost per full-budget arm")
table(
    "Model|1k BF16 d|10k BF16 d|1k NVFP4 d|10k NVFP4 d",
    [
        [
            str(p) + "B",
            a(get(p), "bf16"),
            a(get(p, s=10000), "bf16"),
            a(get(p), "days"),
            a(get(p, s=10000), "days"),
        ]
        for p in plans
    ],
)
para(
    "Do not divide these elapsed times by 100 for a 1% pilot at a different step count. Recompute training FLOPs for the tranche and charge the actual number of network rounds. The 10,000-update pilot can still incur nearly the full 10,000-round transfer bill."
)
head("Scope and stop rules")
para(
    "At 1B test all three batches locally with three paired seeds. At 3B carry the top two and repeat the LR screen around the winner. At 7B confirm the two finalists with measured regional transport. At 32B begin with a single feasibility seed. Require replication before any claim about convergence."
)
note(
    "For early pilots use local compute plus packet trace replay. Release WAN capacity only for finalists. Keep 32B long-run cost separate from the experiment budget."
)
page(
    "E05    /    CODECS",
    "Measure compression at realistic local batches",
    "The existing measurements stop at 16,384 local tokens. All four selected 1,000-step configurations exceed this range.",
)
table(
    "Model|Mean local tokens|Multiple of 16,384|Average upload GB",
    [
        [
            f"{p}B",
            f"{float(get(p)['local']):,.0f}",
            f"{float(get(p)['local'])/16384:.1f}x",
            f"{float(get(p)['workerGB']):.3f}",
        ]
        for p in plans
    ],
)
head("Extend the packet benchmark")
para(
    "Start with GPT-2 random and pretrained plus K2 pretrained. Accumulate 16,384, 65,536, 262,144 and 1,048,576 valid tokens per update. Stream one microbatch at a time. Run 64 successive updates at 50%, 25% and 12.5% density. Start with frozen weights, then repeat finalists with optimizer updates."
)
para(
    "Separate first frame, rounds 2–8 and rounds 9–64. Measure compressed bytes, encode and decode seconds, GPU packing, host transfers, peak memory, scale entropy and residual ratio. Run raw and Zstd level 1 on identical bytes. Record five codec timings per retained frame after a warm-up. Verify every round trip."
)
head("Check whether compression helps")
code(
    "saved_seconds = 8 * (raw_bytes - compressed_bytes) / link_bits_per_s\nnet_gain = saved_seconds - encode_s - decode_s - extra_copy_s"
)
para(
    "Test 33, 100, 333 and 667 Mbps upload. Repeat with 16 simultaneous relay decoders. Include queueing in the second test. If a codec adds latency at a given link rate, retain raw framing for that class. Leave weight downloads unchanged."
)
note(
    "Replace the endpoint clamp in strategy.py only after collecting long-batch data. Hold out one batch size to measure interpolation error."
)
page(
    "E06    /    RESIDUALS",
    "Choose a refresh policy from training data",
    "Question: can a dense round reduce persistent error enough to improve time to target after its traffic cost?",
)
table(
    "Family|Parameters|Purpose",
    [
        ["Control", "Dense BF16, no EF", "Numerical reference"],
        ["Sparse only", "8, 4 or 2 of 16, EF", "No periodic refresh"],
        ["Replacement", "Every 24, 48 or 96", "Dense NVFP4 instead"],
        ["Exact control", "FP32 extra every 48", "Measure reset cost"],
        ["Adaptive", "Trigger by residual norm", "Test event-driven refresh"],
    ],
    [1, 1.43, 1.45],
)
head("Screen before expanding the grid")
para(
    "Use the best two batches from E01. Begin with one proxy and three seeds for 512 updates at 25% density. Run each refresh family with the same input order. Extend the no-refresh control and two best policies to 2,048 updates at all three sparse densities. Include a second branch that switches from 50% to 25%."
)
para(
    "For the adaptive branch use an EMA with decay 0.9 on the residual-to-input norm ratio. If it exceeds 0.60 for four consecutive updates, request a group refresh at the next round with at least 12 updates between refreshes. Track the maximum over workers and the population median. Test false triggers under honest heterogeneity."
)
head("Measure outcomes")
para(
    "Report CE at equal tokens and equal wall time, update cosine against the dense gradient, residual norm before and after refresh, block age P95 and P99, residual energy by layer, clipping rate and cumulative bytes. Keep a failure trace for every divergence."
)
note(
    "Candidate gate: prefer the simplest policy meeting the CE margin with no growth in late residual norms and less than 3% added elapsed time. The 48-step choice is provisional."
)
page(
    "E07    /    TREE",
    "Locate the cost of a second compression",
    "Use the same ordered leaf gradients, assignment weights and initial model in every branch. Set worker density to 25% and keep the same weight download format.",
)
table(
    "Arm|Relay behavior|Question",
    [
        ["A", "Star, no relay", "Baseline sum and traffic"],
        ["B", "Tree with FP32 sums", "Summation order only"],
        ["C", "Dense NVFP4 with EF", "Quantization cost"],
        ["D", "50% NVFP4 without EF", "Uncorrected relay loss"],
        ["E", "50% NVFP4 with EF", "Current design"],
        ["F", "Dense FP8 with EF", "Higher precision fallback"],
    ],
    [0.42, 1.68, 1.7],
)
head("Numerical test")
para(
    "Start at 16 workers with fan-out four to force two levels of aggregation. Repeat at 64 and 256 logical workers with fan-out 8 and 16. Use a deterministic FP64 oracle for the aggregation test. Compare the FP32 control with a tolerance estimated from repeated summation order changes."
)
code("sum_over_time(q_out) = sum_over_time(inputs) + r_start - r_end")
para(
    "Check the identity in each relay before clipping. Sum the signed differences across tiers. Log explicit correction terms for dropped work, clipping, resets and numerical roundoff. No second token normalization is allowed. Exercise nonuniform token counts, especially a partially filled last group."
)
head("Bandwidth test")
para(
    "Hold root bandwidth fixed while comparing star and tree. Then change the root separately. Sweep 2 and 10 Gbps per relay, 10 and 25 Gbps at root, and fan-out 8, 16 and 32. Capture layer-wise completion times, aggregate NIC throughput and CPU saturation."
)
note(
    "Promote arm E only if its paired time to target improves over feasible controls. Prefer B or C when capacity permits and the added compression impairs quality."
)
page(
    "E08    /    WAN",
    "Test slow workers and stale replies",
    "Collect event traces before changing the synchronized baseline. Simulate delayed gradients and lost acknowledgments separately.",
)
head("Trace and replay")
para(
    "Collect one-second samples of upload, download, sustained tokens/s, queue depth, RTT and disconnect events over 24 hours on consenting pilot nodes. Remove personal identifiers. Split calibration and evaluation by node and time. Replay contiguous blocks to preserve correlations. Record the age of every gradient at acceptance."
)
table(
    "Policy|Acceptance rule|Returned model",
    [
        ["Sync", "Current version only", "Latest committed"],
        ["Bounded lag", "Age at most 1 or 2", "Latest committed"],
        ["Deadline", "Reassign missed work", "Latest committed"],
        ["Grouped", "Regional barriers", "Latest committed"],
    ],
    [0.8, 1.5, 1.2],
)
para(
    "Inject 0%, 1%, 5% and 10% delayed workers. Draw a single extra 0.5, 1 or 3 median step durations. Separately inject ACK loss after a successful commit and disconnection before a commit. Reuse trace IDs across arms. Track wasted tokens, duplicates, model refresh bytes and stale residual generations."
)
head("Protocol invariants")
para(
    "A pending update has one identity. A repeated response must never advance the optimizer twice. Reject a stale update before committing its residual. Recover the last ACK and a contiguous weight chain or download a full snapshot. Never apply a delta against a different base digest."
)
para(
    "Compare P50, P95 and P99 latency, slowest-region share, CE at matched tokens, per-worker accepted token fraction and traffic per accepted token. Inspect whether deadline policies bias the data distribution."
)
note(
    "First fix correctness. If an injected retry changes the final accepted work ledger, stop the performance comparison and isolate the failing event sequence."
)
page(
    "E09    /    AUDITS",
    "Calibrate an unannounced residual audit",
    "Commit the old and new residual roots before choosing a sample. Keep a private, replayable audit record. Test the verifier locally before exposing live workers.",
)
table(
    "Variable|Values to test",
    [
        ["Submission sampling", "0.1%, 0.5%, 1%, 2%, 5%"],
        ["Uniform openings", "64, 256, 1,024 groups"],
        ["Extra checks", "None or 16 high-impact groups"],
        ["Proof format", "Individual paths or shared multiproof"],
        ["Verifier service", "Dedicated or shared with relay compute"],
    ],
    [1, 1.7],
)
head("Honest calibration first")
para(
    "Replay the same task across device pairs and deterministic settings. Include near-tied block ranks, zero tensors, extreme scales and partial padding. Estimate absolute and relative conservation errors, rank disagreements and scale drift by layer. Freeze tolerances on calibration data before scoring an independent holdout."
)
para(
    "Start with 3,000 independent honest audit cases. With zero false rejections, the one-sided 95% binomial upper bound is approximately 0.10%. Report uncertainty by hardware family and account for repeated workers. A threshold calibrated on one GPU is insufficient for automatic exclusion."
)
head("Cost measurements")
para(
    "Time residual hashing, proof construction, random readback, wire transfer, full gradient replay and verification. Record the time from submission to ACK. Averages hide synchronized bursts. Test worker counts of 256, 512, 1,024 and 4,096 and replay a fully synchronized arrival burst."
)
code(
    "mean_checks_per_round = audit_probability * worker_count\nmean_replay_FLOPs = audit_probability * total_training_FLOPs\nideal_sample_hit = 1 - (1 - bad_group_fraction)^sample_count"
)
note(
    "Maintain a separate high-risk replay queue. Never infer that all groups are valid from a passing sample. Record unresolved cases separately from confirmed corruption."
)
page(
    "E10    /    ROBUSTNESS",
    "Test what a spot check misses",
    "Use synthetic contributions and isolated training replicas. No sanctions or production decisions should be based on this experiment.",
)
head("Controlled fault families")
para(
    "Inject a duplicate task, a wrong version, a repeated block ID, a nonfinite scale, inconsistent residual accounting, a missing contribution and a bounded wrong-direction contribution. Test a localized error affecting one group separately from diffuse errors affecting 0.01%, 0.1%, 1% and 10% of groups."
)
table(
    "Bad groups|Hit in 256 draws|Hit over 100 attempts*|Hit over 500*",
    [
        [
            f"{float(r['bad_group_pct']):g}%",
            *[
                f"{float(r[k]):.2f}%"
                for k in [
                    "conditional_hit_pct",
                    "hit_pct_100_attacks",
                    "hit_pct_500_attacks",
                ]
            ],
        ]
        for r in csv.DictReader(open("coverage.csv"))
        if r["sampled_groups"] == "256" and 0.009 < float(r["bad_group_pct"]) <= 10
    ],
)
para(
    "*Assumes a 1% independent audit probability, replacement sampling and perfect recognition of every hit. These values are analytic references. Report measured detection separately."
)
head("Compare layered controls")
para(
    "Compare format checks alone, format plus contribution bounds, random openings plus independent replay, and the combined policy. Begin with one faulty worker. Then test 1%, 5% and 10% faulty workers assigned uniformly or to one region. Keep the trusted verifier honest in this experiment."
)
para(
    "Measure accepted corrupt norm, validation loss impact, true and false rejection rates, rounds to detection, replay backlog, recovery time and the final accepted work ledger. Verify that rejected updates cannot reappear through the next residual. Include timeout and abandoned-challenge cases."
)
note(
    "A valid Merkle path proves consistency with a commitment. A complete history check still needs a trusted origin. Treat compromise of a trusted relay as a separate threat model."
)
page(
    "MEASUREMENT",
    "Record one row per event and evaluation",
    "Use an immutable manifest, an append-only event log and a separate evaluation file. Every artifact references the same run ID.",
)
table(
    "Record|Required fields",
    [
        ["Manifest", "Code revision, model, tokenizer, shards, seed, LR, masks"],
        ["Assignment", "Task, worker alias, region, version, tokens, epoch"],
        ["Transport", "Send, receive, queue, payload bytes, codec, retries"],
        ["Numerics", "Gradient norm, residual norm, block age, clipping"],
        ["Commit", "ACK ID, model digest, parent version, residual generation"],
        ["Audit", "Selection, proof size, result, replay latency, reason"],
        ["Evaluation", "Valid tokens, NLL sum, CE, elapsed time, unique tokens"],
    ],
    [0.8, 2.9],
)
head("Timing rules")
para(
    "Use monotonic clocks for local durations. Record synchronized timestamps and uncertainty for cross-host events. Synchronize GPU events around measured kernels. Report setup, training, validation, checkpoint and recovery durations independently. Use end-to-end elapsed time for the primary comparison. Do not add overlapping durations twice."
)
head("Comparisons and uncertainty")
para(
    "Pair runs on initialization, document order and network trace. Bootstrap entire paired runs, preserving time correlation within each run. Report median paired differences and seed-level scatter alongside P90 fleet time. Publish all budget failures and missing data. Distinguish algorithmic FLOPs from device counters."
)
code(
    "CE = sum(negative_log_likelihood) / valid_validation_tokens\nuseful_rate = accepted_training_tokens / elapsed_seconds\nwire_cost = all_link_bytes / accepted_training_tokens\nworker_hours = sum(worker_active_seconds) / 3600"
)
note(
    "Audit selection records and raw shard identifiers remain restricted. Publish anonymized aggregates, reproducible synthetic events and hashes of the immutable inputs."
)
page(
    "DECISION RECORD",
    "Decide whether to proceed",
    "These are initial engineering gates. Freeze them before comparing finalists or publish a documented amendment and rerun the comparison.",
)
table(
    "Gate|Proposed acceptance condition",
    [
        ["G0  Accounting", "No duplicate commits or silent token loss in replay"],
        ["G1  Loss", "All confirmation seeds reach target, CE gap at most 0.02"],
        [
            "G2  Prediction",
            "Median projected step error at most 15% on held-out traces",
        ],
        ["G3  Residuals", "Bounded late norms, recovery tested, refresh cost below 3%"],
        ["G4  Audits", "Honest false rejection upper bound at most 0.1%"],
        ["G5  Capacity", "Queue drains between rounds at the selected load"],
    ],
    [0.9, 2.9],
)
head("Required deliverables")
para(
    "For each arm retain a manifest, raw event rows, checkpoint list, validation trajectory, loss versus tokens, loss versus updates, loss versus time, and a table of training and audit traffic. Include the peak resident memory and effective worker-hours. Archive the distribution of per-layer residual norms."
)
head("Next allocation decision")
para(
    "1B establishes the batch bracket and solver stability. 3B tests whether that bracket survives the second aggregation tier. 7B tests recovery under measured network traces. At 32B choose the smallest passing fleet within 5% of the fastest confirmed time. If no candidate passes, reopen the failed gate before purchasing the next tranche."
)
head("Reproduction package")
para(
    "Use experiment_matrix.csv for the E01 configuration list. Copy run_template.json for each trial. Replace all null values, hash the completed manifest and keep its digest with each event. The package generates forecasts and trial definitions. E01–E10 require training and network instrumentation beyond the supplied packet benchmark."
)
note(
    "First executable priority: validate the dense reference and run the 12 LR screening arms. In parallel, measure one full 16-worker relay under simultaneous upload and decode."
)
finish()
