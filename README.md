# SBUF oversubscription: the compiler spills silently, and the kernel gets slower

**Area:** compiler / performance · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

Kernels with 2, 3, 4 and 6 tiles of 78 KiB per partition alive at once (a partition holds about 207 KiB). All compile without any message and give correct results. From 234 KiB on, the compiler inserts extra DMA (34 DMA instructions for 3 `dma_copy`, 2 each when it fits) and the time per unit of work rises 1.5x. The only trace is the DMA count in `instruction_stats.txt`, where DMA appears as `UNKNOWN(0xd4)`.

## Expected

A warning (or an opt-in error) when the allocator spills, with the tile names and bytes involved, and DMA named as such in `instruction_stats.txt`.

## Why it matters

A kernel can lose a large part of its speed after a small change and nothing reports it. In larger kernels we saw 2-3x slowdowns from this.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
SBUF oversubscription: compile result, DMA count and time on the device
live tiles  KiB/partition  dma_copy written  DMA emitted  correct  us/launch  us per tile-pass
         2            156                 2            4     True      291.7             36.46
         3            234                 3           34     True      862.9             53.93
         4            312                 4           50     True     1247.3             51.97
         6            468                 6           82     True     2020.3             50.51

Written: one dma_copy per input tile plus one for the output; each becomes 2 DMA instructions when it fits.
234 KiB/partition: compiled without any message, 34 DMA instructions for 3 dma_copy (expected 6); 1.5x the time per tile-pass of the 156 KiB case.

VERDICT: REPRODUCED -- the compiler spills silently: correct result, extra DMA, no warning
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
