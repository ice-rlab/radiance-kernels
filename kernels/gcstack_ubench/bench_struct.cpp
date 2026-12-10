// bench_struct -- bucket 8 "struct" via a slow, non-pipelined unit (the integer multiplier).
//
// Measured on the FPGA (2026-12-10, 8 warps): struct 6.01 of 8 (~98% of resident warp
// time), ~34 cycles per warp-mul. The earlier store-based version (now
// bench_struct_stores.cpp / bench_struct_unroll.cpp) read idle ~4.1 of 8, struct 0.01.
//
// 8 warps each issue a long unrolled run of INDEPENDENT integer multiplies. The
// multiplier takes one warp's op at a time (MulDivPipe: req.ready := !busy || resp.fire,
// ~24 cycles per warp mul). The muls have no producers, so RS rows are neither
// memBlocked nor dataBlocked; they just wait for the unit. The RS (8 entries, shared)
// fills, the next mul cannot be admitted (ibuf.valid && !ibuf.ready) -> struct.
//
// Destinations rotate over 8 registers and sources are loop-invariant, so there is no
// RAW chain; any WAW hold-back on a reused destination is also counted as struct.
// 1024 muls x 8 B = 8 KiB, inside the icache, one branch per 1024 instructions.
#ifndef UBENCH_ITERS
#define UBENCH_ITERS 4
#endif

#include "ubench.hpp"

UBENCH_BODY(u) {
  uint32_t s0 = u.tid + 3, s1 = u.tid + 5;
  uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
  ubench_keep(s0);
  ubench_keep(s1);

  #pragma unroll 1
  for (uint32_t i = 0; i < u.iters; ++i) {
    asm volatile(".rept 128\n\t"
                 "mul %0, %8, %9\n\t"
                 "mul %1, %8, %9\n\t"
                 "mul %2, %8, %9\n\t"
                 "mul %3, %8, %9\n\t"
                 "mul %4, %8, %9\n\t"
                 "mul %5, %8, %9\n\t"
                 "mul %6, %8, %9\n\t"
                 "mul %7, %8, %9\n\t"
                 ".endr"
                 : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
                   "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7)
                 : "r"(s0), "r"(s1));
  }

  ubench_sink(u, d0 ^ d1 ^ d2 ^ d3 ^ d4 ^ d5 ^ d6 ^ d7);
}
