# amp_in_a_box — compact guitar-amp DSP for microcontroller pedals

A small, fixed-topology amp model (biquads + asymmetric soft clippers) fitted by black-box
system identification to five Neural Amp Modeler captures of a **Friedman Dirty Shirley** (Mid/Clean-ish,
Up/Rock, Up/More Gain, Up+SD1 boost, Up+Centaur boost), with a header-only C++ engine for
RP2350 / ESP32-S3 / STM32 class parts.

**What is shipped:** ~100 fitted numbers per preset. **What is not:** any `.nam` file, weights or audio
(the repo's clean-room rules and `.gitignore` forbid it). Check the licence of the captures you fit
before you distribute presets derived from them.

## Results (held-out guitar DI, never used for fitting; reference = the 8-channel NAM submodel)

Full model = 25 biquads + 5 clip stages (two-knee). Lite = 13 biquads + 4 clip stages.
"ADAA1" is the anti-aliased mode (recommended for a pedal); "no-AA" is the closest-to-reference mode.

| preset | ESR no-AA | corr | 1/3-oct level err | ESR ADAA1 | corr | 1/3-oct level err |
|---|---|---|---|---|---|---|
| mid_clean | -17.3 dB | 0.9906 | 0.51 dB | -16.1 dB | 0.9885 | 0.80 dB |
| up_rock | -18.1 dB | 0.9923 | 0.79 dB | -17.1 dB | 0.9904 | 1.01 dB |
| up_more_gain | -18.1 dB | 0.9922 | 1.02 dB | -17.4 dB | 0.9910 | 1.16 dB |
| up_sd1 | -17.8 dB | 0.9916 | 1.18 dB | -17.2 dB | 0.9904 | 1.25 dB |
| up_centaur | -17.4 dB | 0.9908 | 1.07 dB | -16.7 dB | 0.9894 | 1.22 dB |
| *lite:* mid_clean | -15.3 dB | 0.9856 | 0.72 dB | -15.9 dB | 0.9894 | 0.96 dB |
| up_rock | -14.7 dB | 0.9832 | 1.63 dB | -14.4 dB | 0.9820 | 1.78 dB |
| up_more_gain | -14.5 dB | 0.9823 | 1.79 dB | -14.2 dB | 0.9810 | 1.91 dB |
| up_sd1 | -12.0 dB | 0.9676 | 2.23 dB | -11.9 dB | 0.9673 | 2.30 dB |
| up_centaur | -13.7 dB | 0.9784 | 1.59 dB | -13.5 dB | 0.9776 | 1.71 dB |

Reading these numbers honestly:

* ESR -18 dB means ~1.6 % of the output energy is not matched (mostly 1.6-6 kHz distortion detail). The
  long-term spectrum is within ~0.3 dB (mean abs, 80 Hz-8 kHz) of the reference and output RMS within 0.5 dB.
* For scale: each NAM file's own 3-channel and 8-channel submodels disagree with each other by -22 to -27 dB ESR
  (measured on a guitar-like signal). The full models sit roughly 4-10 dB above that "model-to-model" floor.
* **The reference is itself a neural approximation of the real amp.** Closeness to the real amp is not measured
  here and cannot be better than the NAM's own error.
* Test material is synthetic guitar-like DI (see `py/synth_di.py`), not a recorded Les Paul. Refit with your
  own DI before trusting the last dB (see below).
* Extra check on the repo's own 15 s stimulus (held-out 8-15 s, repo metric): compact `up_rock` 99.42 % corr,
  -19.3 dB ESR; the repo's default `profile-wav-pair` run on the same capture: 68.5 % corr, -2.6 dB ESR
  (one untuned default run; its 180-channel engine is also far too heavy for these MCUs).

Aliasing (inharmonic energy for a hard-driven sine, `results/aliasing_up_rock.md`): ADAA1 removes 0-20 dB
versus no anti-aliasing (most at high pitches) and is 9-16 dB below the NAM reference's own aliasing for the
1.1 kHz tone.
ADAA adds 0.5 sample of latency per clip stage (2.5 samples = 52 us for the full model;
`Engine::latencySamples()`).

Ablations done on Up/Rock (1500-step runs, test ESR): sag/compression envelope: no benefit (dropped);
256-tap FIR cab instead of biquads: +0.5 dB for 256 MAC/sample (not worth it); 5th clip stage: +0.6 dB;
two-knee clipper: better spectral match; more steps in one basin (6000 vs 1500): no gain; **many random
starts** (8 x 250 steps, keep the best) was the lever that worked (+0.7 dB). Second seed: -18.04 vs -18.15 dB.

## Layout

```
mcu/ampbox.hpp        header-only engine (C++14, float32, no heap/STL/exceptions)
mcu/presets/*.h       10 presets (5 full + 5 lite) + *_knobs.md human-readable stage/EQ tables
mcu/selftest.cpp      stability test: NaN/bounds/silence-decay/preset switching/+6 dBFS, ADAA on+off
mcu/test_engine.cpp   host runner/benchmark (raw float32 in -> out)
py/nam_ref.py         NAM 0.7.0 slimmable-WaveNet renderer (measurement tool; layout verified by exact weight counts)
py/analyze_captures.py  sweeps/harmonics per level
py/synth_di.py, make_data.py, make_one.py   data generation (optional --di-wav for your own DI)
py/amp_model.py, fit.py   differentiable JAX model + multi-start fitter
py/export_cpp.py, verify_cpp.py, summarize.py, alias_test.py, report.py
fits/*.json           fitted parameters (re-exportable); results/ plots and tables
mcu/fx.hpp, pedal_chain.hpp, pedal_patch.hpp, presets/pedal_voices.h   effects + full pedal chain (24 voices)
py/make_pedal_voices.py   generates presets/pedal_voices.h (voice list + input calibration)
pedal/                RP2350 preamp-pedal firmware, host tests and M33 cycle bench -> pedal/README.md
```

## Using the engine

```cpp
#include "ampbox.hpp"
#include "presets/up_rock.h"          // or up_rock_lite.h

static ampbox::Engine<0> amp;         // Engine<N> reserves an N-tap FIR ring; presets here use none
amp.setPreset(&ampbox_presets::up_rock);
amp.setAntiAlias(ampbox::AA::ADAA1);  // or AA::None
amp.setInputGain(1.0f);               // 1.0 = full scale in float [-1,1]; typical humbucker DI peaks 0.2-0.5

// audio callback, 48 kHz mono:
amp.process(in, out, n);
```

* **Sample rate must be 48 kHz** (coefficients are designed for it; re-export for other rates is not automated yet).
* Input level matters: the model is a saturating amp. Calibrate so a hard strum peaks around 0.2-0.5 of full scale.
* `setPreset()` resets state (click). Mute for ~5 ms around a switch.
* Output peak can reach ~0.7 of full scale; `setOutputGain()` trims.

## Will it fit my MCU? (estimates, NOT measured on hardware)

Per sample: full = 25 biquads (~9 FP ops each) + 5 stages x 2 knees (10 sqrt + 10 div with ADAA);
lite = 13 biquads + 4 stages x 1 knee (4 sqrt + 4 div). RAM < 1 KB, flash < 1 KB per preset.

| part | verdict |
|---|---|
| RP2350 (M33, FPU, 150 MHz) | full: roughly 15-25 % of the core budget; lite: ~10 % — [Likely], assumes ~14-cycle hardware sqrt/div |
| STM32 F4/F7/H7 (M4/M7 FPU) | comfortable, same ballpark or better — [Likely] |
| ESP32-S3 | fits, but its FPU has no fast divide/sqrt, so expect the 10 sqrt+div to dominate — [Guessing]; try lite or `AA::None` if tight |
| RP2040 (M0+, no FPU) | **do not use these float builds**: soft-float would eat the whole budget — [Likely]. Needs a fixed-point port of a "tiny" (8 biquad) variant; `fit.py --struct tiny` gives -13.0 dB on Up/Rock. Not done here. |

The engine cross-compiles freestanding with clang for Cortex-M33 and Cortex-M4 (checked), but I could not
run it on a real core here: measure cycles on your board before committing to a design.

## Reproduce / refit with your own DI

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy "jax[cpu]" optax matplotlib
cd amp_in_a_box/py
python -I make_one.py "my_capture.nam" data/ --di-wav my_di_48k.wav     # renders train/test through the capture
python -I fit.py --data data/<tag>.npz --out runs/x --struct five_mix2_nosag --starts 8 --start-steps 250 --steps 2000 --final-eval
python -I export_cpp.py runs/x/params.json --name my_preset --out ../mcu/presets/my_preset.h
python -I verify_cpp.py --data data/<tag>.npz --header ../mcu/presets/my_preset.h --name my_preset --adaa-delay 2.5 --work /tmp/w --mcu ../mcu
g++ -O2 -std=c++14 -I ../mcu ../mcu/selftest.cpp -o /tmp/selftest && /tmp/selftest
```

A full fit takes roughly 20-25 minutes on one CPU core. You can also fit directly against a *recorded* amp:
render your DI through the hardware and feed the pair to `fit.py` (swap the npz arrays `xtr/ytr/xte/yte`).

## Batch 2 — Mesa Boogie Mark IIC (4) and Bogner Uberschall Rev Blue (15, SM57 / Marshall 412)

Same method, one structural change: the cab section is now **3 biquads + a free 256-tap FIR** (`five_mix2_fir`), the
engine runs it as `Engine<256>`. Presets: `mcu/presets/<name>.h` (+ `_knobs.md`), all included by `mcu/presets/batch2.h`;
fitted parameters in `fits/batch2/`, per-preset metrics in `results/batch2/`. Numbers are the **C++ engine** on the
held-out test signal vs the 8-channel NAM submodel (pure delay of the model removed before scoring):

| preset | biquads | NL | FIR | JAX test ESR | C++ ESR (no AA) | corr | C++ ESR (ADAA1) | corr | 1/3-oct err (ADAA) |
|---|---|---|---|---|---|---|---|---|---|
| bogner_cookie_clean | 18 | 5 | 256 | -18.5 dB | -18.5 dB | 0.9929 | -18.2 dB | 0.9924 | 0.94 dB |
| bogner_noon_clean | 18 | 5 | 256 | -17.7 dB | -17.7 dB | 0.9915 | -16.8 dB | 0.9897 | 1.16 dB |
| bogner_instant_gratification_clean | 18 | 5 | 256 | -17.7 dB | -17.7 dB | 0.9915 | -17.2 dB | 0.9907 | 1.05 dB |
| bogner_basher_lead | 18 | 5 | 256 | -16.5 dB | -16.5 dB | 0.9887 | -16.2 dB | 0.9881 | 1.08 dB |
| bogner_noon_lead | 18 | 5 | 256 | -16.4 dB | -16.4 dB | 0.9886 | -16.3 dB | 0.9882 | 1.19 dB |
| bogner_blue_lights_lead | 18 | 5 | 256 | -16.2 dB | -16.2 dB | 0.9879 | -15.9 dB | 0.9873 | 1.17 dB |
| bogner_glazed_lead | 18 | 5 | 256 | -15.9 dB | -15.9 dB | 0.9871 | -15.6 dB | 0.9863 | 1.28 dB |
| bogner_anthem_lead | 18 | 5 | 256 | -15.9 dB | -15.9 dB | 0.9870 | -15.6 dB | 0.9861 | 1.37 dB |
| bogner_holly_rocks_lead | 18 | 5 | 256 | -15.5 dB | -15.6 dB | 0.9860 | -15.2 dB | 0.9848 | 1.33 dB |
| bogner_rosemary_lead | 18 | 5 | 256 | -15.3 dB | -15.3 dB | 0.9851 | -15.0 dB | 0.9843 | 1.20 dB |
| bogner_clover_lead | 18 | 5 | 256 | -15.2 dB | -15.2 dB | 0.9849 | -14.9 dB | 0.9839 | 1.53 dB |
| bogner_darkness_lead | 18 | 5 | 256 | -15.2 dB | -15.2 dB | 0.9848 | -14.9 dB | 0.9840 | 1.27 dB |
| bogner_instant_gratification_lead | 18 | 5 | 256 | -14.9 dB | -15.0 dB | 0.9839 | -14.6 dB | 0.9826 | 1.39 dB |
| bogner_cookie_lead | 18 | 5 | 256 | -14.8 dB | -14.8 dB | 0.9835 | -14.6 dB | 0.9825 | 1.51 dB |
| mesa_phantom_clean | 18 | 5 | 256 | -14.6 dB | -14.6 dB | 0.9829 | -14.2 dB | 0.9822 | 1.32 dB |
| mesa_black_album | 18 | 5 | 256 | -13.9 dB | -13.9 dB | 0.9793 | -13.8 dB | 0.9790 | 1.27 dB |
| bogner_striptaser_lead | 18 | 5 | 256 | -13.8 dB | -13.8 dB | 0.9789 | -13.6 dB | 0.9779 | 1.31 dB |
| mesa_justice | 18 | 5 | 256 | -11.1 dB | -11.1 dB | 0.9604 | -11.0 dB | 0.9601 | 1.63 dB |
| mesa_master_of_puppets | 18 | 5 | 256 | -6.0 dB | -6.0 dB | 0.8651 | -6.0 dB | 0.8648 | 3.47 dB |

Reading the table:
- **ESR** is error energy relative to the target's energy (−10 dB = 10 %, −15 dB = 3.2 %, −18 dB = 1.6 %, −6 dB = 25 %). Mesa *Master Of Puppets* (−6.0 dB, corr 0.865) is
  **not a good match** — treat it as experimental. *Justice* (−11 dB) is audibly approximate too.
- ADAA costs 0.0–0.9 dB ESR in exchange for much lower aliasing (see the aliasing section above).
- **Latency:** the engine has no pure delay. The fitted FIR/biquads sit ~20 samples (≈0.4 ms) behind the NAM capture for most
  Bogner presets; that is group delay of the cab FIR, not an error, and it is removed before scoring.
- Host cost is 155–270 ns/sample (scalar x86, unmeasured on MCU). Rough Cortex-M33 estimate [Guessing]: ~1000 cycles/sample
  (18 biquads, 5 clippers, 256 FIR MACs) ≈ 30–35 % of an RP2350 at 150 MHz. RP2040 is not viable in float.

What does **not** transfer (measured, not assumed):
- Mic variants of the same amp setting (SM57 vs SM58 vs BLEND) are *not* related by a linear filter (1024-tap Wiener fit only
  −6…−9 dB ESR). Only the SM57 / Mar412 captures were fitted; other mics would each need their own fit (warm-starting from the
  SM57 fit is the cheap way). The Mes412 cab (Striptaser only) was not fitted.
- Recipe lessons: (1) the 10-biquad cab cannot represent a mic/cab response — adding a 256-tap FIR moved Justice from −4 dB to −9.5 dB;
  (2) results are strongly start-dependent: Bogner Cookie/Instant-Gratification *Clean* were stuck at −7/−5 dB until warm-started from the
  good *Noon Clean* fit (→ −18.5/−17.7 dB), Black Album gained 2.4 dB warm-started from Justice, while Master Of Puppets never
  escaped its bad basin from any seed or donor tried (5 attempts). Pre-emphasis, STFT-first schedules and data-driven init did not help.
- The batch tooling is `py/batch.py` (resumable), `py/score_batch.py` (export + C++ scoring), `py/align.py` (delay estimate).

## Known limitations

* Static gain structure only; no sag/bias dynamics survived the ablation, so any such behaviour in the real
  amp that the NAM captured is not modelled.
* Each capture is its own preset. Boost modes (SD1/Centaur) are baked in; no live "boost" knob. Interpolating
  between fitted presets is not guaranteed to sound right.
* Parameter fits are non-convex; the shipped fits are best-of-8 starts.
* No oversampling; ADAA1 only. A 2x oversampled build would cost ~2x for the clip section and needs a refit at 96 kHz.
