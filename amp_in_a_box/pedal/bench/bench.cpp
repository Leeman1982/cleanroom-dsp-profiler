// bench.cpp - bare-metal workload for the M33 cycle estimate (m33_cycles.py runs it in an emulator).
// Built with the firmware's compiler and flags; everything is linked into one RAM region (bench.ld),
// like the firmware's SRAM-resident audio path. bench_mark(id) brackets the measured phases.
#include <stdint.h>
#include "pedal_chain.hpp"

extern "C" {
volatile uint32_t g_phase;
__attribute__((noinline)) void bench_mark(uint32_t id) { g_phase = id; __asm volatile("" ::: "memory"); }
}

namespace {
pedal::Chain<48000, 42000, 256> chain;
float in[16], outL[16], outR[16];
uint32_t rng = 22222u;
float noise() { rng = rng * 1664525u + 1013904223u; return (float)(int32_t)rng * (1.f / 2147483648.f); }

float mid[16];
constexpr int kTrans = 40;      // blocks; must cover the 8+8 ms voice dip and the ~9 ms reverb rebuild

// phase ids: cycles are summed from bench_mark(id) to the next bench_mark (id 0 = not reported)
void blocks(int n, uint32_t id) {
  for (int b = 0; b < n; ++b) {
    bench_mark(0);
    for (int i = 0; i < 16; ++i) in[i] = 0.3f * noise();
    bench_mark(id ? id : 0);          // id     : half A (input stage + amp)     -> core 1
    chain.blockA(in, mid);
    bench_mark(id ? id + 1 : 0);      // id + 1 : half B (EQ, mod, delay, reverb) -> core 0
    chain.blockB(mid, in, outL, outR);
  }
  bench_mark(0);
}

void scene(pedal::Patch& p, const pedal::LiveCtl& lc, uint32_t id) {
  bench_mark(id);          // id    : applyA (core 1), a real-time scene change
  chain.applyA(p, lc);
  bench_mark(id + 1);      // id + 1: applyB (core 0)
  chain.applyB(p, lc);
  // transition: voice dip + cab-IR prep, reverb fade/clear/rebuild. Each block gets its own ids
  // (id + 10 + 2b: half A, id + 11 + 2b: half B) so the worst single block can be reported.
  for (int b = 0; b < kTrans; ++b) {
    for (int i = 0; i < 16; ++i) in[i] = 0.3f * noise();
    bench_mark(id + 10 + 2 * b);
    chain.blockA(in, mid);
    bench_mark(id + 11 + 2 * b);
    chain.blockB(mid, in, outL, outR);
  }
  bench_mark(0);
  blocks(8, id + 2);       // steady state afterwards: 8 blocks of 16 samples
}
}  // namespace

int main() {
  chain.init(48000.f);
  pedal::LiveCtl lc;
  // boot patch: the first apply builds everything immediately (not real-time, audio is muted at boot)
  pedal::Patch boot;
  boot.pre.voice = 9; boot.rev.type = 3;
  chain.apply(boot, lc);
  blocks(8, 0);

  // S1 typical: FIR voice, gate, tight boost, digital delay, plate
  pedal::Patch a;
  a.pre.voice = 13; a.boost.mode = 2; a.dly.on = 1; a.dly.mode = 0; a.rev.type = 1;
  scene(a, lc, 1000);

  // S2 heavy: everything on, chorus + tape ping-pong + hall
  pedal::Patch b = a;
  b.comp.on = 1; b.comp.mode = 0; b.wah.on = 1; b.wah.mode = 1; b.boost.mode = 3;
  b.eq.on = 1; for (int i = 0; i < 6; ++i) b.eq.bandOn[i] = 1;
  b.mod.type = 1; b.dly.mode = 1; b.dly.ping = 1; b.dly.mod = 0.5f; b.rev.type = 2; b.rev.size = 1.2f;
  scene(b, lc, 2000);

  // S3 heavy, phaser + analog delay + plate
  pedal::Patch c = b;
  c.mod.type = 4; c.dly.mode = 2; c.rev.type = 1;
  scene(c, lc, 3000);

  // S4: S2 effects with a voice change (FIR voice -> FIR voice)
  pedal::Patch d = b;
  d.pre.voice = 21;
  scene(d, lc, 4000);

  // S5 no-FIR voice (Friedman, 25 biquads), S2 effects
  pedal::Patch e = b;
  e.pre.voice = 2;
  scene(e, lc, 5000);
  bench_mark(0xFFFF);
  return 0;
}

// The firmware links the pico-sdk float library (pico_float, VFP build), which supplies the float
// helpers with FPU instructions. This toolchain's generic libm calls the soft-float __aeabi_* ones;
// replacing them with FPU versions here keeps control-rate costs (apply) comparable to the firmware.
extern "C" {
float __aeabi_fadd(float a, float b) { return a + b; }
float __aeabi_fsub(float a, float b) { return a - b; }
float __aeabi_frsub(float a, float b) { return b - a; }
float __aeabi_fmul(float a, float b) { return a * b; }
float __aeabi_fdiv(float a, float b) { return a / b; }
int __aeabi_fcmpeq(float a, float b) { return a == b; }
int __aeabi_fcmplt(float a, float b) { return a < b; }
int __aeabi_fcmple(float a, float b) { return a <= b; }
int __aeabi_fcmpgt(float a, float b) { return a > b; }
int __aeabi_fcmpge(float a, float b) { return a >= b; }
int __aeabi_fcmpun(float a, float b) { return a != a || b != b; }
int __aeabi_f2iz(float a) { return (int)a; }
unsigned __aeabi_f2uiz(float a) { return (unsigned)a; }
float __aeabi_i2f(int a) { return (float)a; }
float __aeabi_ui2f(unsigned a) { return (float)a; }
}

extern "C" {
extern uint32_t __bss_start__[], __bss_end__[];
extern void (*__init_array_start[])();
extern void (*__init_array_end[])();
__attribute__((noreturn, section(".text._start"))) void _start() {
  for (uint32_t* p = __bss_start__; p < __bss_end__; ++p) *p = 0;
  for (void (**f)() = __init_array_start; f < __init_array_end; ++f) (*f)();
  main();
  for (;;) __asm volatile("bkpt #0");
}
}
