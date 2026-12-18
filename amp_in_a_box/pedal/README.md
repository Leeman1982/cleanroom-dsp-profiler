# Preamp pedal — RP2350 firmware (24 amp voices + effects)

Firmware for a multi-voice guitar preamp / multi-effect on an RP2350 (Raspberry Pi Pico 2 module).
The amp voices are the Wiener–Hammerstein fits from this folder (`../mcu/ampbox.hpp`, 5 Friedman,
4 Mesa Mark IIC, 15 Bogner Uberschall). The effects are new code in `../mcu/fx.hpp`.

**Status: it compiles, passes host tests, and its CPU load is estimated with a cycle model. It has NOT been run on
hardware.** Every timing number below is an estimate until someone measures it on a board (see
[Bring-up](#bring-up-checklist)).

Target board: the pinout of the public **Pedal_DSP_Gtr_Pico2** PCB: Pico 2 module, PCM1808 ADC, PCM5102A DAC,
SSD1306 OLED, 4 encoders, 4 footswitches, master pot, expression jack and 1 NeoPixel. Only that project's pin
numbers are used; none of its code is. A generic `custom` profile is there for other boards.

## Signal chain

```
           core 1  (half A, ~53 % of a 307.2 MHz core)               core 0  (half B, ~40 %, doorbell IRQ)
in ─► DC block ─► gate (key) ─► wah ─► comp (pre) ─► boost ─► AMP VOICE ─►┐
                                                     (biquads + 5 clip    │ one-block handoff
                                                      stages + cab IR)    ▼
      ┌─ EQ (6-band) ─► comp (post) ─► chorus/flanger/vibrato/phaser/tremolo ─► delay ─► reverb ─┐
      └─► master ─► soft bypass (crossfade to the dry input) ─► limiter (-0.5 dBFS) ─► dither ─► DAC (stereo)
```

* **Voices (24):** Friedman Mid Clean, Up Rock, More Gain, SD1 Boost, Centaur · Mesa Phantom Clean, Black Album,
  Justice, Puppets (experimental: weakest fit, −6 dB ESR) · Bogner Cookie/Instant/Noon cleans, Anthem, Basher,
  Blue Lights, Clover, Cookie, Darkness, Glazed, Holly Rocks, Instant Gr, Noon Lead, Rosemary, Striptaser.
  Fit accuracy per voice: `../README.md`. The Bogner voices include their 256-tap SM57 cab IR. The Friedman and Mesa
  voices are preamp-only fits with no cab IR.
* **Gate** (keyed before the amp, applied after it) · **compressor** Studio / Opto / Fast, pre or post amp ·
  **wah** pedal (expression) / auto (envelope) / LFO · **boost** Clean / Tight / Drive ·
  **6-band EQ** (high-pass, low shelf, 2 peaks, high shelf, low-pass; each band on/off) · **modulation** chorus, flanger, vibrato, phaser,
  tremolo · **delay** digital / tape (wow + flutter, saturation) / analog (dark, BBD-style), 20–980 ms, tap
  tempo with note divisions, ping-pong, ducking · **reverb** plate (Dattorro), hall, room (8-line FDN),
  pre-delay, modulation · **limiter** and TPDF dither to 24 bit.
* A **voice change** dips the amp output (8 ms out, swap, 8 ms in). Delay and reverb tails carry on. Running two
  amp engines for a crossfade does not fit the CPU budget.
* A **reverb type or size change** fades the old tail out (5 ms), then clears the 168 KB reverb memory over about
  11 blocks, so the change takes 9 ms in total. Changing mix, decay, tone or pre-delay keeps the tail.

## Hardware and pins (`firmware/src/board.h`)

| function | GPIO | notes |
|---|---|---|
| I2S BCLK / LRCK | 14 / 15 | arduino-pico PIO I2S needs LRCK = BCLK + 1 (static_assert) |
| I2S DOUT (to PCM5102A) / DIN (from PCM1808) | 16 / 17 | full duplex in one PIO state machine |
| MCLK (PCM1808 system clock) | 21 | CLOCK GPOUT0 = clk_sys / 25 = 12.288 MHz (256 fs) |
| OLED SDA / SCL (SSD1306 @ 0x3C) | 0 / 1 | |
| encoders A / B / switch | 2,5,8,18 / 3,6,9,19 / 4,7,10,20 | |
| footswitches | 11, 12, 13, 22 | |
| master pot / expression | 26 / 27 | ADC |
| NeoPixel | 28 | |
| SMPS mode | 23 | driven HIGH = PWM mode (lower ripple) |

**Pico 2 module caveat [certain, from the module's schematic]:** GPIO23, 24, 25 and 29 are not on the module's edge
pins. They drive the SMPS power-save pin, sense VBUS, drive the LED and read VSYS/3. If the PCB wires a mute
relay to GP23 or a bypass switch to GP24, those **cannot work** with a Pico 2 module. The firmware leaves them alone
and uses a click-free soft bypass, plus an output fade on boot and before flash writes.

## Clocks

* `pedal_dsp_gtr` (default) runs at **307.2 MHz**. That is 12 MHz × 128 / 5 (VCO 1536 MHz), and it is the only
  frequency near 300 MHz with integer dividers for 48 kHz audio: MCLK = clk/25 = 12.288 MHz and the I2S PIO divider
  = 25.0, so fs is exactly 48 kHz with no fractional-divider jitter. 196.608 MHz, a common audio choice, cannot
  be made exactly from the 12 MHz crystal.
* The core voltage is raised to 1.20 V and the QSPI flash clock divider to 4 (76.8 MHz). This is done in
  `initVariant()`, before USB and core 1 start. After every flash write the flash timing is restored, because the
  SDK's flash routines reset it.
  **Risk [guessing]:** 307.2 MHz is about 2× the rated 150 MHz. Many RP2350 boards run at 300+ MHz, but it is
  not guaranteed for every chip or temperature. 1.20 V is my guess at a safe setting, not a characterised one.
* `pedal_dsp_gtr_stock` runs at **150 MHz**: fs = 48828 Hz, MCLK = clk/12. **It does not have the CPU for this
  chain.** Half A alone estimates at 92–110 % of a 150 MHz core. Use it only to bring up I2S, the UI and storage
  if the overclock fails.

## CPU budget (estimates)

Cycle model: Unicorn Cortex-M33 emulation with a per-instruction cost table (`bench/m33_cycles.py`). It assumes
zero-wait SRAM, no dual-issue and 3-cycle VFMA. It is a model, not a measurement: assume **±30 %**.
The whole audio path runs from SRAM (`firmware/tools/check_ram_path.py` checks the linked ELF).
Budget at 307.2 MHz / 48 kHz: 6400 cycles per sample.

| scene (steady state) | half A (core 1) | half B (core 0) | both on one core |
|---|---|---|---|
| S1 typical: Bogner voice + IR, gate, tight boost, digital delay, plate | 49 % | 23 % | 73 % |
| S2 heavy: comp, auto-wah, drive, 6-band EQ, chorus, tape ping-pong, hall | 53 % | 41 % | 93 % |
| S3 heavy: phaser, analog delay, plate | 53 % | 34 % | 87 % |
| S5 S2 effects + 25-biquad Friedman voice (no IR) | 44 % | 40 % | 85 % |

That is why the chain is split over both cores, at the cost of one extra 333 µs block of latency:
* Core 1 does I2S and half A.
* Core 0 runs half B in a highest-priority SIO doorbell interrupt, so the OLED and USB code cannot delay it.

On a scene change the worst single block, including the scene's setup code, estimates at ≤ 73 % on either core.
To keep it there:
* The new voice's cab-IR transform runs one partition per block while the old voice fades out.
* The reverb memory is cleared in chunks.

Two things the model does not include, and which only hardware can show:
* XIP-cache misses in the scene-setup code (`applyA`/`applyB` and the end of a reverb rebuild run from flash).
* I2S/DMA interrupt time.

One queued silent block (`kPrime`) absorbs a single late block. The serial log every 2 s shows:
* pipeline load and peak;
* each core's load;
* the overrun count. This is the number that matters.

**Latency [likely]:** ≈ 2 ms analogue-in to analogue-out: input block 0.33 ms, pipeline 0.33, output queue
0.33 to 0.67, ADC and DAC filters ≈ 0.75. Not measured.

## Controls (4-encoder board)

| control | turn | press | hold |
|---|---|---|---|
| ENC1 | voice | HOME ↔ EDIT | GLOBAL page |
| ENC2 | parameter | next page | |
| ENC3 | value | section on/off | fine steps |
| ENC4 | drive | | save scene |
| FS1–FS3 | | scene 1–3 of the bank | FS1 / FS3: bank down / up |
| FS4 | | tap tempo | bypass |

* **Edit pages:** AMP, GATE, COMP, WAH, BOOST, EQ, MOD, DELAY, REVERB, OUTPUT.
* **GLOBAL page:** input trim, expression on/off, heel/toe calibration, save globals, factory reset (hold).
* **Pots:** the master pot has an audio taper. The expression pedal can control volume, wah, drive, delay mix,
  reverb mix or modulation depth.
* **NeoPixel:** scene colour; blue = bypassed; flashes on tap; white = input clip.
* **Storage:** 12 scenes (4 banks × 3) in one 4 KB flash sector, CRC-checked and verified after writing. The
  output fades to silence during the write.
* **Factory banks:** Friedman (clean, crunch, lead), Mesa (clean, rhythm, lead), Bogner (clean, noon, basher),
  Bogner leads (Clover, Darkness, Rosemary).

## Input level calibration

Each voice has an input calibration (`in_cal_db` in `../mcu/presets/pedal_voices.h`): ADC full scale (dBu at
the input jack) minus the level the capture was recorded at, so a guitar drives the model as hard as it drove the
real amp. Two assumptions sit in it:
* **ADC full scale = +2.73 dBu.** That is the PCM1808's 3.0 Vpp at 5 V behind a **unity-gain** front end
  **[guessing]**: I don't know the board's input buffer gain.
* **The capture level.** The Bogner captures declare +19 dBu, so their calibration is −16.27 dB. The Friedman and
  Mesa captures don't say, so +12 dBu is assumed, giving −9.27 dB **[guessing]**.

If a voice feels too hot or too cold, correct it with the GLOBAL input trim, or change `ADC_FS_DBU` /
`ASSUMED_CAPTURE_DBU` in `py/make_pedal_voices.py` and regenerate.

## Build, test, measure

```bash
# host tests: every voice, every effect, voice/reverb switching, delay timing, reverb RT60, comp curve, gate,
# 300 random patches, FFT convolution vs direct FIR
cd pedal/test && g++ -O2 -std=c++14 -Wall -Wextra -I ../../mcu host_test.cpp -o host_test && ./host_test

# firmware (PlatformIO; envs: pedal_dsp_gtr = 307.2 MHz default, pedal_dsp_gtr_stock = 150 MHz, custom)
cd pedal/firmware && pio run                     # flash: pio run -t upload, or copy .pio/build/*/firmware.uf2
python3 tools/check_ram_path.py .pio/build/pedal_dsp_gtr/firmware.elf \
        ~/.platformio/packages/toolchain-rp2040-earlephilhower/bin/arm-none-eabi-objdump

# cycle estimates (needs: pip install unicorn capstone pyelftools)
cd pedal/bench && ./build.sh && python3 m33_cycles.py build [--fma 1] [--profile]
```

## Bring-up checklist

1. Flash `pedal_dsp_gtr_stock` first. Check the OLED, encoders, footswitches and the serial log. The audio will
   overrun at 150 MHz; that is expected.
2. Flash `pedal_dsp_gtr`. The log should say `sys 307200000 Hz fs 48000.000`. If it fails to boot, or the flash
   corrupts, the overclock or flash timing is the suspect: try `VREG_VOLTAGE_1_25` or a lower clock in
   `src/clocks.cpp`.
3. Check MCLK on GPIO21 (12.288 MHz) and BCLK on GPIO14 (3.072 MHz).
4. Watch `overruns` while switching scenes and voices. It must stay at 0. If it doesn't, the per-core loads in the
   log show which half is too slow.
5. Measure the latency with a loopback (an impulse in, a scope on the output).

## Known limitations

* Not run on hardware (see above). The overclock, VREG and flash timing are the riskiest parts.
* "Studio grade" is limited by the converters. The PCM1808 is about 99 dB dynamic range and the PCM5102A about
  112 dB [likely, datasheet typical values]. The input is mono (left channel). The DSP is float32, and the amp
  models' own rounding noise is about −85 to −91 dBFS at idle. This is model noise, not feedback.
* There is no tuner, looper, IR loader or USB audio.
* Changing the reverb type cuts its tail. A voice change dips the amp for 16 ms.
* Mesa *Master of Puppets* is a weak fit, flagged "(exp)" on screen.
* The amp voices are captures of a few settings of each amp, not full amp models: tone controls are the EQ, not
  the amp's own tone stack.
