// Host tests for the pedal signal chain (fx.hpp + pedal_chain.hpp + all voices).
//   g++ -O2 -std=c++14 -I ../../mcu host_test.cpp -o host_test && ./host_test
// Checks: finite/bounded output for every voice and effect type, fuzzed random patches, silence decay,
// click-free voice switching, delay timing, hall RT60, compressor static curve, gate behaviour, host speed,
// FFT cabinet convolution == direct FIR.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>
#include "pedal_chain.hpp"

using Chain = pedal::Chain<48000, 42000, 256>;
static const float FS = 48000.f;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

// --- plucked-string test signal (Karplus-Strong), roughly guitar-like level (-12 dBFS peaks at the ADC)
struct Pluck {
  std::vector<float> buf; int pos = 0; float last = 0.f; uint32_t rng = 1;
  float frand() { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) / 8388608.f) - 1.f; }
  void pluck(float hz, float amp) { buf.assign((int)(FS / hz), 0.f); for (auto& v : buf) v = amp * frand(); pos = 0; }
  float tick() { if (buf.empty()) return 0.f; float v = buf[pos]; int nx = (pos + 1) % buf.size(); buf[pos] = 0.996f * 0.5f * (v + buf[nx]); pos = nx; return v; }
};
static std::vector<float> makeGuitar(float seconds, float level = 0.25f) {
  std::vector<float> x((size_t)(seconds * FS), 0.f);
  Pluck s[3]; const float chord[4][3] = {{82.4f, 123.5f, 164.8f}, {110.f, 164.8f, 220.f}, {98.f, 146.8f, 196.f}, {73.4f, 110.f, 146.8f}};
  for (size_t i = 0; i < x.size(); ++i) {
    if (i % (size_t)(0.5f * FS) == 0) { int c = (i / (size_t)(0.5f * FS)) % 4; for (int k = 0; k < 3; ++k) s[k].pluck(chord[c][k], level); }
    x[i] = s[0].tick() + s[1].tick() + s[2].tick();
  }
  return x;
}

struct Result { float peak = 0.f, maxJump = 0.f; bool finite = true; double ns = 0.0; };
static Result run(Chain& ch, pedal::Patch& p, pedal::LiveCtl& lc, const std::vector<float>& x, std::vector<float>* outL = nullptr,
                  int switchAt = -1, int newVoice = 0) {
  Result r; const int B = 16; float L[B], R[B]; float prev = 0.f;
  if (outL) outL->clear();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (size_t i = 0; i + B <= x.size(); i += B) {
    if (switchAt >= 0 && (int)i == switchAt) p.pre.voice = newVoice;
    ch.apply(p, lc);
    ch.process(&x[i], L, R, B);
    for (int k = 0; k < B; ++k) {
      if (!isfinite(L[k]) || !isfinite(R[k])) r.finite = false;
      r.peak = fmaxf(r.peak, fmaxf(fabsf(L[k]), fabsf(R[k])));
      r.maxJump = fmaxf(r.maxJump, fabsf(L[k] - prev)); prev = L[k];
      if (outL) outL->push_back(L[k]);
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  r.ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / x.size();
  return r;
}

static Chain& freshChain() { static Chain* c = nullptr; if (!c) c = new Chain(); new (c) Chain(); c->init(FS); return *c; }

int main() {
  const auto gtr = makeGuitar(2.0f);
  std::vector<float> silence((size_t)(3.0f * FS), 0.f);
  pedal::LiveCtl lc;

  // 1) every voice, dry chain + full fx chain
  printf("== every voice (dry, then all effects on)\n");
  for (int v = 0; v < ampbox_presets::kNumVoices; ++v) {
    for (int fxOn = 0; fxOn < 2; ++fxOn) {
      Chain& ch = freshChain(); pedal::Patch p; p.pre.voice = v;
      if (fxOn) { p.comp.on = 1; p.boost.mode = 2; p.eq.on = 1; p.eq.bandOn[2] = 1; p.eq.g[2] = 4.f; p.mod.type = 1; p.dly.on = 1; p.rev.type = 2; }
      else { p.rev.type = 0; }
      Result r = run(ch, p, lc, gtr);
      CHECK(r.finite, "voice %d fx %d non-finite", v, fxOn);
      CHECK(r.peak <= 1.0f, "voice %d fx %d peak %g", v, fxOn, r.peak);
      if (fxOn) printf("  %-20s peak %.3f  host %.0f ns/sample\n", ampbox_presets::kVoices[v].name, r.peak, r.ns);
    }
  }
  // 2) every effect type / mode
  printf("== every effect type\n");
  for (int mt = 0; mt <= 5; ++mt) for (int dm = 0; dm < 3; ++dm) for (int rt = 0; rt <= 3; ++rt) {
    Chain& ch = freshChain(); pedal::Patch p; p.pre.voice = 12; p.mod.type = mt; p.mod.fb = 0.7f; p.dly.on = 1; p.dly.mode = dm;
    p.dly.ping = (rt & 1); p.dly.fb = 0.8f; p.rev.type = rt; p.rev.decay = 0.9f; p.wah.on = (mt == 2); p.wah.mode = mt % 3;
    p.comp.on = 1; p.comp.mode = dm; p.comp.post = rt & 1; p.boost.mode = (mt + dm) % 4;
    Result r = run(ch, p, lc, gtr);
    CHECK(r.finite && r.peak <= 1.0f, "mod %d dly %d rev %d: finite %d peak %g", mt, dm, rt, r.finite, r.peak);
  }
  printf("  %d combinations ok so far\n", 6 * 3 * 4);
  // 3) silence decay with everything on (tails must die, no limit cycles, no DC)
  printf("== silence decay\n");
  {
    Chain& ch = freshChain(); pedal::Patch p; p.pre.voice = 13; p.mod.type = 2; p.mod.fb = 0.9f; p.dly.on = 1; p.dly.fb = 0.6f;
    p.rev.type = 2; p.rev.decay = 0.6f; p.gate.on = 0;
    run(ch, p, lc, gtr);
    std::vector<float> tail; std::vector<float> longSil((size_t)(20.f * FS), 0.f);
    run(ch, p, lc, longSil, &tail);
    float lastSec = 0.f; for (size_t i = tail.size() - (size_t)FS; i < tail.size(); ++i) lastSec = fmaxf(lastSec, fabsf(tail[i]));
    printf("  peak in the 20th second of silence: %.2e (%.0f dBFS)\n", lastSec, 20 * log10f(lastSec + 1e-12f));
    CHECK(lastSec < 1e-3f, "tail did not decay: %g", lastSec);
  }
  // 4) click-free voice switching: largest sample step during a switch vs. steady playing
  printf("== voice switching (8 ms dip out / 8 ms in)\n");
  {
    pedal::Patch p; p.pre.voice = 0; p.rev.type = 0;
    Chain& ch = freshChain();
    Result steady = run(ch, p, lc, gtr);
    float worst = 0.f;
    for (int v = 1; v < ampbox_presets::kNumVoices; v += 3) {
      Chain& c2 = freshChain(); pedal::Patch q = p; q.pre.voice = 0;
      Result r = run(c2, q, lc, gtr, nullptr, (int)(1.0f * FS) / 16 * 16, v);
      worst = fmaxf(worst, r.maxJump);
      CHECK(r.finite && r.peak <= 1.f, "switch to %d", v);
    }
    printf("  max sample step steady %.3f, during switches %.3f\n", steady.maxJump, worst);
    CHECK(worst < 2.5f * steady.maxJump + 0.05f, "switch click: %g vs %g", worst, steady.maxJump);
  }
  // 5) delay timing + feedback
  printf("== delay timing\n");
  {
    Chain& ch = freshChain(); pedal::Patch p; p.pre.voice = 11; p.rev.type = 0; p.gate.on = 0;
    p.dly.on = 1; p.dly.mode = 0; p.dly.ping = 0; p.dly.ms = 250.f; p.dly.fb = 0.5f; p.dly.mix = 1.f; p.dly.mod = 0.f; p.dly.duck = 0.f;
    p.dly.loCutHz = 20.f; p.dly.hiCutHz = 20000.f;
    // run the chain once to settle delay glide, then measure on an impulse-like burst
    std::vector<float> settle((size_t)(1.5f * FS), 0.f); run(ch, p, lc, settle);
    std::vector<float> x((size_t)(1.2f * FS), 0.f); for (int i = 0; i < 48; ++i) x[i] = 0.3f * sinf(6.283f * 1000.f * i / FS);
    std::vector<float> y; run(ch, p, lc, x, &y);
    auto energyAt = [&](float t0) { double e = 0; for (int i = (int)(t0 * FS) - 200; i < (int)(t0 * FS) + 400; ++i) e += y[i] * y[i]; return e; };
    int pk = 0; float pv = 0; for (int i = (int)(0.15f * FS); i < (int)(0.4f * FS); ++i) if (fabsf(y[i]) > pv) { pv = fabsf(y[i]); pk = i; }
    double e1 = energyAt(0.25f), e2 = energyAt(0.5f);
    printf("  first echo peak at %.1f ms (set 250, preamp group delay included), echo2/echo1 %.2f dB (fb 0.5 -> -6 dB)\n",
           1000.f * pk / FS, 10 * log10(e2 / e1));
    CHECK(fabsf(1000.f * pk / FS - 250.f) < 4.f, "echo time");
    CHECK(fabs(10 * log10(e2 / e1) + 6.02) < 1.5, "feedback ratio");
  }
  // 6) hall RT60 vs setting (impulse into the reverb only)
  printf("== reverb decay\n");
  {
    static ampfx::Reverb<42000> rv;
    for (int t = 1; t <= 3; ++t) {
      new (&rv) ampfx::Reverb<42000>();
      rv.configure((ampfx::Reverb<42000>::Type)t, 1.0f, FS); rv.set(0.5f, 0.3f, 0.f, 1.f, 0.f);
      std::vector<float> e; e.reserve((size_t)(8 * FS));
      for (int i = 0; i < (int)(8 * FS); ++i) { float L, R; rv.tick(i == 0 ? 1.f : 0.f, i == 0 ? 1.f : 0.f, L, R); e.push_back(L - (i == 0 ? 1.f : 0.f)); }
      // Schroeder backward integration -> T30 (fit -5..-35 dB)
      std::vector<double> sch(e.size()); double acc = 0; for (int i = (int)e.size() - 1; i >= 0; --i) { acc += (double)e[i] * e[i]; sch[i] = acc; }
      int i5 = -1, i35 = -1; for (size_t i = 0; i < sch.size(); ++i) { double d = 10 * log10(sch[i] / sch[0]); if (i5 < 0 && d < -5) i5 = i; if (i35 < 0 && d < -35) { i35 = i; break; } }
      const char* nm[] = {"", "plate", "hall", "room"};
      float rt = (i35 > 0 && i5 >= 0) ? 2.f * (i35 - i5) / FS : -1.f;
      float expect = (t == 2) ? 0.8f + 7.f * 0.25f : (t == 3 ? 0.3f + 1.2f * 0.25f : -1.f);
      printf("  %-5s RT60 (T30) %.2f s%s\n", nm[t], rt, expect > 0 ? "" : "  (plate: decay set 0.5 -> Dattorro decay 0.585)");
      if (expect > 0) { printf("        set %.2f s\n", expect); CHECK(rt > 0.6f * expect && rt < 1.5f * expect, "%s rt60 %g vs %g", nm[t], rt, expect); }
      CHECK(rt > 0.2f, "%s decays implausibly fast", nm[t]);
    }
  }
  // 7) compressor static curve (Studio mode, 4:1 at -24 dB, knee 8 dB, steady sine)
  printf("== compressor static curve\n");
  {
    ampfx::Compressor c; c.on = true; c.set(ampfx::Compressor::Studio, -24.f, 4.f, 5.f, 50.f, 0.f, 1.f, FS);
    for (float lvl : {-40.f, -24.f, -12.f, 0.f}) {
      const float a = powf(10.f, lvl / 20.f) * 1.41421f; float gin = 0, gout = 0; c.reset();
      for (int i = 0; i < (int)FS; ++i) { float x = a * sinf(6.2831853f * 1000.f * i / FS); float y = c.tick(x); if (i > FS / 2) { gin += x * x; gout += y * y; } }
      float gr = 10 * log10f(gout / gin);
      float over = lvl - (-24.f), expect = (2 * over <= -8.f) ? 0.f : (2 * over >= 8.f ? (0.25f - 1.f) * over : (0.25f - 1.f) * (over + 4.f) * (over + 4.f) / 16.f);
      printf("  in %+5.1f dB RMS: gain %+6.2f dB (theory %+6.2f)\n", lvl, gr, expect);
      CHECK(fabsf(gr - expect) < 1.0f, "comp curve at %g", lvl);
    }
  }
  // 8) gate: closes on hiss, opens on playing
  printf("== noise gate\n");
  {
    ampfx::NoiseGate g; g.on = true; g.set(-60.f, 80.f, 70.f, FS); g.reset();
    float gHiss = 1.f; uint32_t r = 7;
    for (int i = 0; i < (int)FS; ++i) { r = r * 1664525u + 1013904223u; gHiss = g.key(((r >> 8) / 8388608.f - 1.f) * 1e-4f); }   // -80 dBFS hiss
    float gPlay = 0.f; for (int i = 0; i < 2400; ++i) gPlay = g.key(0.1f * sinf(6.283f * 200.f * i / FS));
    printf("  gain on -80 dBFS hiss %.4f, while playing %.3f\n", gHiss, gPlay);
    CHECK(gHiss < 0.01f && gPlay > 0.95f, "gate");
  }
  // 9) fuzz: 300 random patches (each 0.25 s), random voice switches, random expression
  printf("== fuzz 300 random patches\n");
  {
    Chain& ch = freshChain(); uint32_t r = 12345; auto u = [&]() { r = r * 1664525u + 1013904223u; return (r >> 8) / 16777216.f; };
    std::vector<float> seg(gtr.begin(), gtr.begin() + (size_t)(0.25f * FS));
    float worst = 0.f; bool fin = true;
    for (int k = 0; k < 300; ++k) {
      pedal::Patch p;
      p.pre.voice = (uint8_t)(u() * ampbox_presets::kNumVoices); p.pre.driveDb = -12 + 24 * u(); p.pre.adaa = u() > 0.3f;
      p.gate.on = u() > 0.5f; p.gate.thrDb = -80 + 40 * u();
      p.comp.on = u() > 0.5f; p.comp.mode = (uint8_t)(u() * 3); p.comp.post = u() > 0.5f; p.comp.ratio = 1 + 19 * u(); p.comp.thrDb = -50 + 50 * u(); p.comp.makeupDb = 12 * u();
      p.wah.on = u() > 0.7f; p.wah.mode = (uint8_t)(u() * 3); p.wah.q = 1 + 9 * u();
      p.boost.mode = (uint8_t)(u() * 4); p.boost.gainDb = 18 * u();
      p.eq.on = u() > 0.5f; for (int b = 0; b < 6; ++b) { p.eq.bandOn[b] = u() > 0.5f; p.eq.g[b] = -15 + 30 * u(); p.eq.q[b] = 0.3f + 5 * u(); }
      p.mod.type = (uint8_t)(u() * 6); p.mod.rateHz = 0.05f + 8 * u(); p.mod.depth = u(); p.mod.mix = u(); p.mod.fb = -0.9f + 1.8f * u();
      p.dly.on = u() > 0.4f; p.dly.mode = (uint8_t)(u() * 3); p.dly.ping = u() > 0.5f; p.dly.ms = 10 + 990 * u(); p.dly.fb = 0.98f * u(); p.dly.mix = u(); p.dly.mod = u(); p.dly.duck = u();
      p.rev.type = (uint8_t)(u() * 4); p.rev.size = 0.3f + 1.2f * u(); p.rev.decay = u(); p.rev.damp = u(); p.rev.mix = u(); p.rev.preMs = 200 * u();
      p.out.exprTarget = (uint8_t)(u() * 7);
      lc.expr = u() > 0.3f ? u() : -1.f; lc.tapMs = u() > 0.5f ? 200 + 800 * u() : 0.f; lc.master = u(); lc.bypass = u() > 0.9f;
      Result res = run(ch, p, lc, seg);
      fin = fin && res.finite; worst = fmaxf(worst, res.peak);
    }
    printf("  all finite: %s, worst peak %.3f\n", fin ? "yes" : "NO", worst);
    CHECK(fin && worst <= 1.f, "fuzz");
  }
  // 10) cabinet convolution: block FFT path (used by the chain) == direct-form FIR (reference)
  printf("== cab convolution: partitioned FFT (deferred IR prep) vs direct FIR\n");
  {
    static ampbox::Engine<256> a, b;
    float worstRel = 0.f;
    for (int v = 0; v < ampbox_presets::kNumVoices; ++v) {
      a.setPreset(ampbox_presets::kVoices[v].preset);
      b.setPresetDeferred(ampbox_presets::kVoices[v].preset);          // the real-time path: one partition per call
      int steps = 0;
      while (!b.prepareStep()) ++steps;
      CHECK(steps <= 16, "voice %d needs %d prepare steps", v, steps);
      a.setInputGain(0.5f); b.setInputGain(0.5f);
      float emax = 0.f, pk = 1e-9f;
      uint32_t r = 7u;
      for (int blk = 0; blk < 600; ++blk) {
        float in[16], o1[16], o2[16];
        for (int i = 0; i < 16; ++i) { r = r * 1664525u + 1013904223u; in[i] = 0.5f * (float)(int32_t)r / 2147483648.f; }
        for (int i = 0; i < 16; ++i) o1[i] = a.tick(in[i]);
        b.processBlock16(in, o2);
        for (int i = 0; i < 16; ++i) { emax = fmaxf(emax, fabsf(o1[i] - o2[i])); pk = fmaxf(pk, fabsf(o1[i])); }
      }
      worstRel = fmaxf(worstRel, emax / pk);
    }
    printf("  worst |fft - direct| / peak over all voices: %.2g (%.0f dB)\n", worstRel, 20.f * log10f(worstRel + 1e-30f));
    CHECK(worstRel < 1e-5f, "fft convolution mismatch %g", worstRel);
  }
  // 11) real-time reverb rebuild (fade old tail, clear the arena over blocks, build) == an immediate build
  printf("== reverb type change in real time\n");
  {
    using Rv = ampfx::Reverb<42000>;
    static Rv ref, rt;
    new (&ref) Rv(); new (&rt) Rv();
    ref.configure(Rv::Plate, 0.8f, FS); ref.set(0.6f, 0.4f, 20.f, 0.5f, 0.3f);
    rt.configure(Rv::Hall, 1.2f, FS); rt.set(0.9f, 0.2f, 0.f, 0.5f, 0.f);
    uint32_t r = 11u;
    float L, R;
    for (int i = 0; i < (int)FS; ++i) { r = r * 1664525u + 1013904223u; const float x = 0.3f * (float)(int32_t)r / 2147483648.f; rt.tick(x, x, L, R); }
    rt.configure(Rv::Plate, 0.8f, FS, false); rt.set(0.6f, 0.4f, 20.f, 0.5f, 0.3f);
    int blocks = 0; float stepMax = 0.f, prev = L;
    bool finite = true;
    while (rt.rebuilding() && blocks < 1000) {
      rt.service();
      ++blocks;
      if (!rt.rebuilding()) break;      // built: keep it in step with ref (same LFO phase)
      for (int i = 0; i < 16; ++i) { rt.tick(0.f, 0.f, L, R); stepMax = fmaxf(stepMax, fabsf(L - prev)); prev = L; finite &= std::isfinite(L) && std::isfinite(R); }
    }
    // from here both must produce the same output for the same input
    float dmax = 0.f, pk = 1e-9f;
    for (int i = 0; i < 2 * (int)FS; ++i) {
      const float x = (i == 0) ? 1.f : 0.f;
      float l1, r1, l2, r2;
      ref.tick(x, x, l1, r1); rt.tick(x, x, l2, r2);
      dmax = fmaxf(dmax, fmaxf(fabsf(l1 - l2), fabsf(r1 - r2))); pk = fmaxf(pk, fabsf(l1 - x));
    }
    printf("  rebuild took %d blocks (%.1f ms), largest step while fading %.3g, then |rt - immediate| = %.2g\n",
           blocks, blocks * 16 * 1000.f / FS, stepMax, dmax);
    CHECK(finite && blocks > 0 && blocks < 40, "rebuild blocks %d finite %d", blocks, finite);
    CHECK(dmax <= 1e-6f * pk, "real-time rebuild differs from immediate build: %g", dmax);
  }
  printf(fails ? "HOST TEST FAILED (%d)\n" : "HOST TEST PASSED\n", fails);
  return fails != 0;
}
