#!/usr/bin/env python3
"""Cycle ESTIMATE of the pedal chain on a Cortex-M33 (RP2350), by emulation + a static cost model.

Runs build/bench.bin (see build.sh) in Unicorn (Cortex-M33 model) and charges every executed
instruction from a per-instruction-class table. bench_mark(id) calls in bench.cpp delimit phases.

The model assumes zero-wait SRAM (code and data), no dual issue, no bus contention from DMA / the
other core, Cortex-M4F-like FPU timings. It is an estimate (expect +-30 %), not a measurement:
the firmware prints the real DSP load over USB serial once it runs on hardware.

usage: m33_cycles.py [build_dir] [--fma N]   (--fma: cycles charged for VFMA/VMLA, default 3)
"""
import sys
from unicorn import Uc, UcError, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn.arm_const import UC_CPU_ARM_CORTEX_M33, UC_ARM_REG_SP, UC_ARM_REG_R0
from capstone import Cs, CS_ARCH_ARM, CS_MODE_THUMB, CS_MODE_MCLASS, CS_MODE_V8

args = [a for a in sys.argv[1:] if not a.startswith("--")]
bdir = args[0] if args else "build"
fma = 3
if "--fma" in sys.argv:
    fma = int(sys.argv[sys.argv.index("--fma") + 1])

BASE, SIZE = 0x20000000, 4 << 20
code = open(f"{bdir}/bench.bin", "rb").read()
syms = {}
for line in open(f"{bdir}/bench.sym"):
    p = line.split(maxsplit=2)
    if len(p) == 3:
        syms[p[2].strip()] = int(p[0], 16)
start, mark = syms["_start"], syms["bench_mark(unsigned long)"] if "bench_mark(unsigned long)" in syms else syms["bench_mark"]

cs = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS | CS_MODE_V8)
FMA = ("vfma", "vfms", "vfnma", "vfnms", "vmla", "vmls", "vnmla", "vnmls")
BRANCH = ("b", "bl", "bx", "blx", "cbz", "cbnz", "tbb", "tbh")


def cost_of(mn, ops):
    base = mn.split(".")[0]
    if base.startswith(FMA):
        return fma, False
    if base in ("vdiv", "vsqrt"):
        return 14, False
    if base in ("vldr", "vstr"):
        return 2, False
    if base in ("vldmia", "vldmdb", "vstmia", "vstmdb", "vpush", "vpop", "vldm", "vstm"):
        return 1 + ops.count(",") + 1 if "-" not in ops else 1 + 8, False
    if base.startswith("v"):
        return 1, False
    if base in ("ldrd", "strd"):
        return 3, False
    if base.startswith(("ldm", "stm", "push", "pop")):
        n = ops.count(",") + 1
        return 1 + n, "pc" in ops
    if base.startswith(("ldr", "str")):
        return 2, ("pc" in ops.split(",")[0])
    if base in ("sdiv", "udiv"):
        return 6, False
    b = base.rstrip("w").rstrip(".")
    for br in BRANCH:
        if base == br or (base.startswith("b") and len(base) in (3, 4) and br == "b" and base not in ("bic", "bics", "bfc", "bfi")):
            return (3 if base in ("tbb", "tbh") else 1), True
    if base in ("mov", "add") and ops.startswith("pc"):
        return 1, True
    return 1, False


import bisect
fsyms = sorted((a & ~1, n) for n, a in syms.items() if a >= BASE)
faddr = [a for a, _ in fsyms]
prof_on = "--profile" in sys.argv
prof = {}
cur_phase = [0]

def fn_of(a):
    i = bisect.bisect_right(faddr, a) - 1
    return fsyms[i][1] if i >= 0 else "?"

cache = {}
st = {"cyc": 0, "ins": 0, "prev_end": None, "prev_br": False}
marks = []


def hook(uc, addr, size, _):
    c = cache.get(addr)
    if c is None:
        raw = bytes(uc.mem_read(addr, size))
        ins = next(cs.disasm(raw, addr), None)
        c = cost_of(ins.mnemonic, ins.op_str) if ins else (1, False)
        cache[addr] = c
    if st["prev_br"] and addr != st["prev_end"]:
        st["cyc"] += 2                      # taken branch: pipeline refill
    st["cyc"] += c[0]
    st["ins"] += 1
    if prof_on:
        key = (cur_phase[0], fn_of(addr))
        prof[key] = prof.get(key, 0) + c[0]
    st["prev_end"] = addr + size
    st["prev_br"] = c[1]
    if addr == mark:
        idv = uc.reg_read(UC_ARM_REG_R0)
        marks.append((idv, st["cyc"], st["ins"]))
        cur_phase[0] = idv
        if idv == 0xFFFF:
            uc.emu_stop()


mu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
mu.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M33)
mu.mem_map(BASE, SIZE)
mu.mem_write(BASE, code)
mu.reg_write(UC_ARM_REG_SP, BASE + SIZE - 64)
mu.hook_add(UC_HOOK_CODE, hook)
try:
    mu.emu_start(start | 1, 0)
except UcError as e:
    print("emulation stopped:", e, "after", st["ins"], "instructions")

tot = {}
for i in range(len(marks) - 1):
    idv = marks[i][0]
    c = tot.setdefault(idv, [0, 0])
    c[0] += marks[i + 1][1] - marks[i][1]
    c[1] += marks[i + 1][2] - marks[i][2]

names = {1000: "S1 typical (FIR voice, gate, boost, digital delay, plate)",
         2000: "S2 heavy (all on: comp, auto-wah, drive, 6-band EQ, chorus, tape ping-pong, hall)",
         3000: "S3 heavy (phaser, analog delay, plate)",
         4000: "S4 S2 effects, voice change to another FIR voice",
         5000: "S5 S2 effects, 25-biquad Friedman voice (no FIR)"}
KTRANS = 40
B307, B150 = 307.2e6 / 48000.0, 150e6 / 48828.125
BLK307 = 16 * B307
print(f"VFMA cost {fma} cycles. Budget per sample: {B307:.0f} cycles @307.2 MHz, {B150:.0f} @150 MHz")
print("steady state after the scene change (cycles per sample, % of one core):")
print(f"{'scenario':62s} {'A cyc':>6s} {'B cyc':>6s} {'A+B':>6s} | {'A@307':>6s} {'B@307':>6s} {'1core@307':>9s} {'A+B@150':>8s}")
for k, nm in names.items():
    if k + 2 in tot:
        ca, cb = tot[k + 2][0] / 128.0, tot.get(k + 3, [0])[0] / 128.0
        print(f"{nm[:62]:62s} {ca:6.0f} {cb:6.0f} {ca + cb:6.0f} | {100 * ca / B307:5.1f}% {100 * cb / B307:5.1f}% {100 * (ca + cb) / B307:8.1f}% {100 * (ca + cb) / B150:7.1f}%")
print("scene change, worst single 16-sample block on each core @307.2 MHz (100% = 333 us = overrun):")
for k, nm in names.items():
    if k in tot:
        a_, b_ = tot[k][0], tot.get(k + 1, [0])[0]
        A = [tot.get(k + 10 + 2 * i, [0])[0] for i in range(KTRANS)]
        B = [tot.get(k + 11 + 2 * i, [0])[0] for i in range(KTRANS)]
        w1 = max([a_ + A[0]] + A[1:]); w0 = max([b_ + B[0]] + B[1:])
        print(f"  {nm[:2]}: applyA {a_ / 307.2:5.1f} us, applyB {b_ / 307.2:5.1f} us | worst block core1 (A) {100 * w1 / BLK307:5.1f}%"
              f", core0 (B) {100 * w0 / BLK307:5.1f}%  | transition blocks max A {100 * max(A) / BLK307:5.1f}% B {100 * max(B) / BLK307:5.1f}%")

if prof_on:
    for ph in sorted({k[0] for k in prof}):
        if ph == 0 or ph == 0xFFFF:
            continue
        items = sorted(((v, f) for (p, f), v in prof.items() if p == ph), reverse=True)[:8]
        tot = sum(v for (p, f), v in prof.items() if p == ph)
        print(f"phase {ph}: {tot} cycles")
        for v, f in items:
            print(f"   {100*v/tot:5.1f}%  {f[:100]}")
