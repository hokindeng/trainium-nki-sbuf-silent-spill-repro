#!/usr/bin/env python3
"""When the tiles alive at the same time exceed SBUF, the compiler neither errors nor warns: it
inserts extra DMA (spills to HBM). The result stays correct, the kernel gets slower,
and nki.simulate shows nothing. The only trace is the DMA count in instruction_stats.txt.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import os
import sys
import time
import tempfile
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 20000            # one tile = 78 KiB per partition; a partition holds about 207 KiB


PASSES = 8


def make(ntiles):
    @nki.jit
    def live_in(x):
        out = nl.ndarray((P, F), nl.float32, buffer=nl.shared_hbm)
        ts = [nl.ndarray((P, F), nl.float32, buffer=nl.sbuf) for _ in range(ntiles)]
        for i, t in enumerate(ts):
            nisa.dma_copy(dst=t, src=x[i * P:(i + 1) * P, 0:F])
        acc = nl.ndarray((P, F), nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        for k in range(PASSES):                          # every pass reads every tile: all stay alive
            for t in ts:
                nisa.tensor_tensor(dst=acc, data1=acc, data2=t, op=nl.add if k % 2 == 0 else nl.multiply)
        nisa.dma_copy(dst=out, src=acc)
        return out
    return live_in


def dma_count(art):
    c = trn.instruction_counts(art)
    return sum(v for k, v in c.items() if "0xd4" in k or "DMA" in k.upper())


def main():
    trn.header("SBUF oversubscription: compile result, DMA count and time on the device")
    dev = trn.Device(0)
    rows = []
    print(f"{'live tiles':>10s} {'KiB/partition':>14s} {'dma_copy written':>17s} {'DMA emitted':>12s} {'correct':>8s} {'us/launch':>10s} {'us per tile-pass':>17s}")
    for ntiles in (1, 2, 3, 5):
        x = np.random.default_rng(4).standard_normal((ntiles * P, F), dtype=np.float32)
        ref = np.zeros((P, F), np.float32)
        x = (1 + 1e-3 * x).astype(np.float32)
        for k in range(PASSES):
            for i in range(ntiles):
                ref = ref + x[i * P:(i + 1) * P] if k % 2 == 0 else ref * x[i * P:(i + 1) * P]
        art = tempfile.mkdtemp(prefix=f"spill{ntiles}_")
        neff, _ = trn.compile_trn2(make(ntiles), x, artifacts_dir=art)
        model = dev.load(neff)
        io = trn.neff_io(neff)
        (in_name,) = list(io["inputs"])
        xt = dev.tensor("x", x)
        yt = dev.tensor("y", np.zeros((P, F), np.float32))
        ins, outs = {in_name: xt.tensor_ref}, {"output_0": yt.tensor_ref}
        dev.s.execute(model.model_ref, ins, outs)
        got = dev.read(yt, (P, F), np.float32)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            dev.s.execute(model.model_ref, ins, outs)
            ts.append(time.perf_counter() - t0)
        us = float(np.median(ts)) * 1e6
        kib = (ntiles + 1) * F * 4 // 1024
        per = us / (ntiles * PASSES)
        rows.append((ntiles, kib, dma_count(art), us, per))
        ok = np.allclose(got, ref, rtol=1e-4, atol=1e-4)
        print(f"{ntiles + 1:10d} {kib:14d} {ntiles + 1:17d} {dma_count(art):12d} {str(ok):>8s} {us:10.1f} {per:17.2f}")
    fits, over = rows[0], rows[1]
    print("\nWritten: one dma_copy per input tile plus one for the output; each becomes 2 DMA instructions when it fits.")
    print(f"{over[1]} KiB/partition: compiled without any message, {over[2]} DMA instructions for {over[0] + 1} dma_copy "
          f"(expected {2 * (over[0] + 1)}); {over[4] / fits[4]:.1f}x the time per tile-pass of the {fits[1]} KiB case.")
    return trn.verdict(over[2] > 2 * (over[0] + 1), "the compiler spills silently: correct result, extra DMA, no warning")


if __name__ == "__main__":
    sys.exit(main())
