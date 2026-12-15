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

## Known limitations

* Static gain structure only; no sag/bias dynamics survived the ablation, so any such behaviour in the real
  amp that the NAM captured is not modelled.
* Each capture is its own preset. Boost modes (SD1/Centaur) are baked in; no live "boost" knob. Interpolating
  between fitted presets is not guaranteed to sound right.
* Parameter fits are non-convex; the shipped fits are best-of-8 starts.
* No oversampling; ADAA1 only. A 2x oversampled build would cost ~2x for the clip section and needs a refit at 96 kHz.
