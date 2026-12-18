#!/bin/sh
# Build the benchmark with the firmware's toolchain and CPU flags (arduino-pico RP2350: softfp ABI).
# usage: ./build.sh [extra flags]   e.g.  ./build.sh -ffp-contract=off
set -e
TC=${TC:-$HOME/.platformio/packages/toolchain-rp2040-earlephilhower/bin}
OUT=${OUT:-build}
mkdir -p "$OUT"
"$TC/arm-none-eabi-g++" -mcpu=cortex-m33 -mthumb -march=armv8-m.main+fp+dsp -mfloat-abi=softfp \
  -O2 -fno-math-errno -fno-exceptions -fno-rtti -fno-threadsafe-statics -ffunction-sections -fdata-sections \
  -std=gnu++17 -I../../mcu "$@" bench.cpp -T bench.ld -nostartfiles --specs=nosys.specs \
  -Wl,--gc-sections -lm -o "$OUT/bench.elf"
"$TC/arm-none-eabi-objcopy" -O binary "$OUT/bench.elf" "$OUT/bench.bin"
"$TC/arm-none-eabi-nm" -C "$OUT/bench.elf" > "$OUT/bench.sym"
"$TC/arm-none-eabi-size" "$OUT/bench.elf"
