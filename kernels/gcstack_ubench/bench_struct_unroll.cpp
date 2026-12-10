// bench_struct_unroll -- bucket 8 "struct", fixed version of bench_struct.
//
// bench_struct (8 stores + addi + bnez per iteration) measured struct 0.01, idle 4.17
// of 8 on 2026-12-10: the stores were admitted into the RS, and the loop branch every
// 10 instructions stalled fetch, so the ibuf was empty -> "idle" outranks "struct".
//
// Fix: the same independent stores, unrolled so there is one branch per 1024 stores.
// The ibuf always holds the next store; once the RS / LSU are full it cannot be
// admitted (ibuf.valid && !ibuf.ready) -> struct.
//
// 1024 stores x 8 B = 8 KiB, inside the 16 KiB L0 icache. Each thread writes its own
// column (stride 64 words); stores have no rd, so no data or WAW/WAR dependence.
#ifndef UBENCH_ITERS
#define UBENCH_ITERS 32   // 32 x 1024 = 32k stores per thread, same total as bench_struct
#endif

#include "ubench.hpp"

UBENCH_BODY(u) {
  uint32_t acc = u.tid;
  __global uint32_t* p = u.gmem + u.tid;

  #pragma unroll 1
  for (uint32_t i = 0; i < u.iters; ++i) {
    asm volatile(".rept 128\n\t"
                 "sw.global %0, 0x000(%1)\n\t"
                 "sw.global %0, 0x100(%1)\n\t"
                 "sw.global %0, 0x200(%1)\n\t"
                 "sw.global %0, 0x300(%1)\n\t"
                 "sw.global %0, 0x400(%1)\n\t"
                 "sw.global %0, 0x500(%1)\n\t"
                 "sw.global %0, 0x600(%1)\n\t"
                 "sw.global %0, 0x700(%1)\n\t"
                 ".endr"
                 :: "r"(acc), "r"(p) : "memory");
  }

  ubench_sink(u, acc);
}
