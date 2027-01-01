# Probes of the CPU matrix products (stage 21, second round)

Research code of section 8 of `../FULL_LOG.md`; none of it is part of a release.

| File | What it does |
|---|---|
| `fprev.py` | Recovers the order in which MKL adds the K products of a float32 `F.linear` (FPRev: +-2^100 among ones): `python fprev.py K M N [K M N ...]` prints the summation tree, e.g. `chain[0..191] +(chain[192..383])` for K = 384 |
| `emu.c`, `emu_test.py` | A C model of that order (blocks of 192 in K, fused multiply-adds from 0, blocks added in order) against `F.linear`: `gcc -O2 -mfma -shared -fPIC -o emu.so emu.c; python emu_test.py ./emu.so` |
| `own_kernel.cpp`, `own_kernel_test.py` | An AVX-512 kernel (12 x 32 tile, prepacked weights) with the same bits, compared with MKL for bits and speed: `g++ -O3 -march=native -fopenmp -shared -fPIC -o own_kernel.so own_kernel.cpp; python own_kernel_test.py ./own_kernel.so` |
| `two_team_split.cpp`, `two_team_split.py` | The two-thread-team split of every big product with a native helper thread and core pinning (a torch extension; needs `-fopenmp`): fast in isolation, 10 times slower in the model under WSL2 |
| `overlap_probe.py`, `gemm_overlap.py` | Whether parallel branches of a CUDA graph overlap, and what two independent products gain from two streams |
