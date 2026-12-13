# Graceful departure smoke test

Run in the extracted directory with CUDA, NumPy, torch 2.15 and torchao 0.18.

    python edu_exit.py > exit.txt
    python -c 'import edu_exit; edu_exit.variable_speed()' > varying.txt

Both tables use the header in exit.txt. B counts 256-token sequences.
mid, next and final are worker validation CE after the departure round, one
update later and at the end. master is final server CE. debt and remaining
are L2 norms before and after the last upload for EF runs. For drop the
remaining residual is discarded. Zero placeholders are used outside EF.

Each run uses the same 393216 tokens for its seed. The first half uses
three workers and the second half uses two. The single GPU executes
workers sequentially from one shared decoded snapshot. Varying toggles
allocations every 12 steps. No transport, timing or process lifecycle
is simulated. The q event is injected during a round before upload.
BF16 and FP8 broadcast full weights. All NVFP4 modes broadcast quantized
master minus last reconstructed worker weights, with a shared BF16 reference.
nvfp4 has no gradient feedback. drop and flush carry FP32 feedback on
weighted gradients. flush substitutes one corrected FP32 packet for
the departing worker's last NVFP4 packet. Remaining workers keep residuals.
The test ends without draining those workers. Gradient accounting is
before clipping and optimizer transformations.
