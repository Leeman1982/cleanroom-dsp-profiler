#!/usr/bin/env python3
"""Verify that the audio path of the firmware executes from SRAM, not XIP flash.

Walks the static call graph (bl / blx / b / b.w to direct targets, and long-range veneers, which are
`ldr.w pc, [pc]` + a literal address) from the two audio entry points in the linked ELF:

  audioLoop()   core 1: I2S + half A of the chain, every block
  dspBellIsr()  core 0: half B of the chain, a doorbell interrupt every block

Every function reached is listed with its address. A function in flash (0x10000000-0x10ffffff) is an
error unless it is listed in ALLOWED (scene changes; the I2S driver, called once per block). The walk
does not descend into allowed functions. Indirect calls (function pointers, virtuals) are not followed:
the chain has none on the audio path.

usage: check_ram_path.py firmware.elf [path/to/arm-none-eabi-objdump]
"""
import re
import subprocess
import sys

elf = sys.argv[1]
objdump = sys.argv[2] if len(sys.argv) > 2 else "arm-none-eabi-objdump"
dis = subprocess.run([objdump, "-d", "-C", "--no-show-raw-insn", elf], capture_output=True, text=True).stdout

# control-rate calls that may run from flash (cold XIP misses cost time on a scene change, nothing more)
ALLOWED = [
    re.compile(r"::applyA\("), re.compile(r"::applyB\("), re.compile(r"Chain<.*>::apply\("),
    # I2S driver (arduino-pico, in flash): one block-sized read and write per 16-frame block
    re.compile(r"^I2S::read\(unsigned char\*"), re.compile(r"^I2S::write\(unsigned char const\*"),
    # last step of a reverb type/size change (once per change, in core 0's interrupt): new arena layout +
    # coefficients (powf/expf). Its first run after a while also costs XIP cache misses.
    re.compile(r"Reverb<.*>::build\("),
]

funcs, calls, veneer_lit, cur = {}, {}, {}, None
head = re.compile(r"^([0-9a-f]{8}) <(.+)>:$")
call = re.compile(r"\s(bl|blx|b\.w|b)\s+([0-9a-f]+) <(.+?)(\+0x[0-9a-f]+)?>\s*$")
word = re.compile(r"^\s*[0-9a-f]+:\s+\.word\s+0x([0-9a-f]+)")
for line in dis.splitlines():
    m = head.match(line)
    if m:
        cur = m.group(2)
        funcs[cur] = int(m.group(1), 16)
        calls.setdefault(cur, set())
        continue
    if not cur:
        continue
    c = call.search(line)
    if c and c.group(3) != cur:
        calls[cur].add(c.group(3))
    if cur.endswith("_veneer"):
        w = word.match(line)
        if w:
            veneer_lit[cur] = int(w.group(1), 16) & ~1

by_addr = {}
for f, a in funcs.items():
    by_addr.setdefault(a, f)
for v, tgt in veneer_lit.items():          # a veneer "calls" the function at its literal address
    if tgt in by_addr:
        calls[v].add(by_addr[tgt])


def in_flash(a):
    return 0x10000000 <= a < 0x11000000


def allowed(f):
    return any(p.search(f) for p in ALLOWED)


def walk(root):
    seen, todo = set(), [root]
    while todo:
        f = todo.pop()
        if f in seen or f not in funcs:
            continue
        seen.add(f)
        if allowed(f):
            continue
        todo.extend(calls.get(f, ()))
    return seen


bad = 0
roots = [f for f in funcs if f.startswith("audioLoop(") or "dspBellIsr(" in f]
if len(roots) < 2:
    print("missing entry point(s): found", roots)
    bad += 1
for r in roots:
    reach = walk(r)
    print(f"{r}  @0x{funcs[r]:08x}: {len(reach)} functions reachable")
    for f in sorted(reach, key=lambda k: funcs[k]):
        if f.endswith("_veneer"):
            continue
        fl = in_flash(funcs[f])
        tag = "ram  " if not fl else ("flash (allowed)" if allowed(f) else "FLASH")
        if fl and not allowed(f):
            bad += 1
        print(f"   {tag:5s} 0x{funcs[f]:08x}  {f[:110]}")
print("RESULT:", "FAIL - flash code on the audio path" if bad else "OK - audio path is in SRAM (except the allowed control-rate calls)")
sys.exit(1 if bad else 0)
