// fx.hpp - effects for the amp_in_a_box preamp pedal (RP2350 / any FPU MCU).
//
//  * header-only, C++14, no heap, no STL, no exceptions, float32
//  * every process path is O(1) per sample; coefficient design (sinf/cosf/powf/tanf) only happens in
//    the set*() / control() calls, which the chain runs once per audio block, never per sample
//  * all recursive state is protected against denormals (kDenorm injection) because Cortex-M33 has no
//    flush-to-zero in the Arduino build
//
// Algorithms (all public / textbook; no third-party code):
//   Biquad          RBJ "Audio EQ Cookbook" (R. Bristow-Johnson), transposed direct form II
//   Svf             topology-preserving SVF (V. Zavalishin, "The Art of VA Filter Design")
//   NoiseGate       peak detector + hysteresis + hold, keyed by the clean input
//   Compressor      feed-forward log-domain gain computer with soft knee (Giannoulis/Massberg/Reiss 2012)
//   Boost           clean / mid-hump / soft-clip drive with closed-form first-order ADAA
//   Modulation      chorus, flanger, vibrato (Hermite-interpolated delay), 6-stage phaser, tremolo
//   StereoDelay     digital / tape / analog voicing, ping-pong, wow+flutter, ducking, 16-bit storage
//   PlateReverb     J. Dattorro, "Effect Design Part 1", JAES 45(9), 1997 (figure-of-eight tank)
//   HallReverb      8-line feedback delay network, Hadamard mixing, per-line RT60 + HF damping (Jot)
//   Limiter         stereo-linked peak limiter + soft ceiling
#pragma once
// AMP_HOT marks the per-sample / per-block audio path. Firmware builds define it as
// __attribute__((section(".time_critical.amp"))) so that code runs from SRAM instead of XIP flash
// (the whole chain runs per sample, its code does not fit the 16 KB XIP cache). Host builds: empty.
#ifndef AMP_HOT
#define AMP_HOT
#endif
// keep GCC from turning a zeroing/copy loop back into a memset/memcpy call (those are in flash on the RP2350)
#if defined(__GNUC__) && !defined(__clang__)
#define AMP_NO_LIBCALL __attribute__((optimize("no-tree-loop-distribute-patterns")))
#else
#define AMP_NO_LIBCALL
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace ampfx {

constexpr float kPi = 3.14159265358979f;
constexpr float kTwoPi = 6.28318530718f;
constexpr float kDenorm = 1e-20f;

AMP_HOT inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float dbToGain(float db) { return powf(10.f, 0.05f * db); }               // control rate only
inline float msToCoef(float ms, float fs) {                                      // y += c * (x - y)
  return ms <= 0.f ? 1.f : 1.f - expf(-1000.f / (ms * fs));
}

// ---- fast approximations used per sample ---------------------------------------------------------
union F32 { float f; uint32_t u; };
AMP_HOT inline float fastLog2(float x) {           // x > 0, |error| < 0.005 (0.03 dB)
  F32 v; v.f = x;
  const float e = (float)((int)((v.u >> 23) & 255) - 128);   // poly(m) below ~ 1 + log2(m) on [1,2)
  v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;  // mantissa in [1,2)
  const float m = v.f;
  return e + (-0.34484843f * m + 2.02466578f) * m - 0.67487759f;
}
AMP_HOT inline float fastExp2(float p) {           // |rel error| < 2e-4
  if (p < -126.f) p = -126.f;
  if (p > 126.f) p = 126.f;
  int w = (int)p;
  if (p < (float)w) --w;                   // floor
  const float z = p - (float)w;
  F32 v; v.u = (uint32_t)(w + 127) << 23;
  return v.f * (1.f + z * (0.6960656422f + z * (0.2244943373f + z * 0.0794402384f)));
}
AMP_HOT AMP_HOT inline float fastTanPi(float x) {  // tan(pi*x) for 0 <= x <= 0.2 (f/fs), Pade, rel. error < 1e-4
  const float t = kPi * x, t2 = t * t;
  return t * (15.f - t2) / (15.f - 6.f * t2);
}
AMP_HOT inline float ampToDb(float a) { return 6.0205999f * fastLog2(a); }               // 20*log10
AMP_HOT inline float powToDb(float p) { return 3.0103f * fastLog2(p); }                  // 10*log10
AMP_HOT inline float dbToGainFast(float db) { return fastExp2(db * 0.16609640f); }
AMP_HOT inline float sin2pi(float ph) {            // ph in [0,1): sin(2*pi*ph), |error| < 1e-3
  float x = 2.f * ph - 1.f;                // [-1,1)  ->  -sin(pi*x) has the right sign below
  float y = 4.f * x * (1.f - fabsf(x));
  y = 0.225f * (y * fabsf(y) - y) + y;
  return -y;
}
// algebraic soft clip y = x / sqrt(1 + x^2) and its exact first-order ADAA (cancellation-free:
//   (F(u)-F(u1))/(u-u1) with F = sqrt(1+u^2) simplifies to (u+u1)/(s+s1), no branch, no 0/0)
AMP_HOT inline float softclip(float x) { return x / sqrtf(1.f + x * x); }
struct AdaaSoftclip {
  float u1 = 0.f, s1 = 1.f;
  void reset() { u1 = 0.f; s1 = 1.f; }
  AMP_HOT inline float tick(float u) {
    const float s = sqrtf(1.f + u * u);
    const float y = (u + u1) / (s + s1);
    u1 = u; s1 = s;
    return y;
  }
};

struct Lfo {
  float ph = 0.f, inc = 0.f;
  void setRate(float hz, float fs) { inc = hz / fs; }
  AMP_HOT inline float tick() { ph += inc; if (ph >= 1.f) ph -= 1.f; return ph; }   // returns phase
};

// ---- filters ------------------------------------------------------------------------------------
enum class BQ : uint8_t { LP, HP, BP, Peak, LowShelf, HighShelf, Notch, AllPass };

struct Biquad {
  float b0 = 1.f, b1 = 0.f, b2 = 0.f, a1 = 0.f, a2 = 0.f;
  float z1 = 0.f, z2 = 0.f;
  void reset() { z1 = z2 = 0.f; }
  AMP_HOT inline float tick(float x) {
    const float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2 + kDenorm;
    z2 = b2 * x - a2 * y;
    return y;
  }
  // RBJ cookbook; f0 is clamped to (10 Hz, 0.45 fs)
  void design(BQ t, float f0, float Q, float gainDb, float fs) {
    f0 = clampf(f0, 10.f, 0.45f * fs);
    Q = clampf(Q, 0.1f, 30.f);
    const float w0 = kTwoPi * f0 / fs, c = cosf(w0), s = sinf(w0), al = s / (2.f * Q);
    const float A = powf(10.f, gainDb / 40.f);
    float B0, B1, B2, A0, A1, A2;
    switch (t) {
      case BQ::LP: B0 = (1 - c) * 0.5f; B1 = 1 - c; B2 = B0; A0 = 1 + al; A1 = -2 * c; A2 = 1 - al; break;
      case BQ::HP: B0 = (1 + c) * 0.5f; B1 = -(1 + c); B2 = B0; A0 = 1 + al; A1 = -2 * c; A2 = 1 - al; break;
      case BQ::BP: B0 = al; B1 = 0; B2 = -al; A0 = 1 + al; A1 = -2 * c; A2 = 1 - al; break;
      case BQ::Notch: B0 = 1; B1 = -2 * c; B2 = 1; A0 = 1 + al; A1 = -2 * c; A2 = 1 - al; break;
      case BQ::AllPass: B0 = 1 - al; B1 = -2 * c; B2 = 1 + al; A0 = 1 + al; A1 = -2 * c; A2 = 1 - al; break;
      case BQ::Peak: B0 = 1 + al * A; B1 = -2 * c; B2 = 1 - al * A; A0 = 1 + al / A; A1 = -2 * c; A2 = 1 - al / A; break;
      case BQ::LowShelf: {
        const float sq = 2.f * sqrtf(A) * al;
        B0 = A * ((A + 1) - (A - 1) * c + sq); B1 = 2 * A * ((A - 1) - (A + 1) * c); B2 = A * ((A + 1) - (A - 1) * c - sq);
        A0 = (A + 1) + (A - 1) * c + sq; A1 = -2 * ((A - 1) + (A + 1) * c); A2 = (A + 1) + (A - 1) * c - sq;
      } break;
      default: {  // HighShelf
        const float sq = 2.f * sqrtf(A) * al;
        B0 = A * ((A + 1) + (A - 1) * c + sq); B1 = -2 * A * ((A - 1) + (A + 1) * c); B2 = A * ((A + 1) + (A - 1) * c - sq);
        A0 = (A + 1) - (A - 1) * c + sq; A1 = 2 * ((A - 1) - (A + 1) * c); A2 = (A + 1) - (A - 1) * c - sq;
      } break;
    }
    const float inv = 1.f / A0;
    b0 = B0 * inv; b1 = B1 * inv; b2 = B2 * inv; a1 = A1 * inv; a2 = A2 * inv;
  }
};

struct OnePole {               // y += c (x - y)
  float c = 1.f, y = 0.f;
  void setHz(float hz, float fs) { c = 1.f - expf(-kTwoPi * clampf(hz, 1.f, 0.49f * fs) / fs); }
  AMP_HOT inline float lp(float x) { y += c * (x - y) + kDenorm; return y; }
  AMP_HOT inline float hp(float x) { return x - lp(x); }
  void reset() { y = 0.f; }
};

struct Svf {                   // Zavalishin TPT state-variable filter
  float a1 = 0.f, a2 = 0.f, a3 = 0.f, k = 1.f, ic1 = 0.f, ic2 = 0.f;
  float lp = 0.f, bp = 0.f, hp = 0.f;
  void set(float fc, float Q, float fs) {
    const float g = tanf(kPi * clampf(fc, 10.f, 0.45f * fs) / fs);
    k = 1.f / clampf(Q, 0.3f, 30.f);
    a1 = 1.f / (1.f + g * (g + k)); a2 = g * a1; a3 = g * a2;
  }
  AMP_HOT void setFast(float fc, float Q, float fs) {   // fc <= 0.2*fs, no libm (per-block use)
    const float g = fastTanPi(clampf(fc, 10.f, 0.2f * fs) / fs);
    k = 1.f / clampf(Q, 0.3f, 30.f);
    a1 = 1.f / (1.f + g * (g + k)); a2 = g * a1; a3 = g * a2;
  }
  AMP_HOT inline void tick(float x) {
    const float v3 = x - ic2;
    const float v1 = a1 * ic1 + a2 * v3;
    const float v2 = ic2 + a2 * ic1 + a3 * v3;
    ic1 = 2.f * v1 - ic1 + kDenorm; ic2 = 2.f * v2 - ic2;
    lp = v2; bp = v1; hp = x - k * v1 - v2;
  }
  void reset() { ic1 = ic2 = 0.f; }
};

// ---- delay lines --------------------------------------------------------------------------------
AMP_HOT inline float hermite(float xm1, float x0, float x1, float x2, float t) {
  const float c1 = 0.5f * (x1 - xm1);
  const float c2 = xm1 - 2.5f * x0 + 2.f * x1 - 0.5f * x2;
  const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
  return ((c3 * t + c2) * t + c1) * t + x0;
}

template <int N>                // float ring, N must be a power of two
struct DelayF {
  static_assert((N & (N - 1)) == 0, "N must be a power of two");
  float buf[N];
  uint32_t w = 0;
  void clear() { memset(buf, 0, sizeof(buf)); w = 0; }
  AMP_HOT inline void write(float x) { buf[w & (N - 1)] = x; ++w; }
  AMP_HOT inline float at(uint32_t d) const { return buf[(w - 1u - d) & (N - 1)]; }  // d=0: newest
  AMP_HOT inline float frac(float d) const {                                         // d >= 1, < N-3
    const uint32_t i = (uint32_t)d;
    const float t = d - (float)i;
    return hermite(at(i - 1u), at(i), at(i + 1u), at(i + 2u), t);
  }
};

// 16-bit ring of arbitrary length (long delays; -96 dBFS storage noise, fine inside a decaying echo)
template <int N>
struct DelayI16 {
  int16_t buf[N];
  int w = 0;
  void clear() { memset(buf, 0, sizeof(buf)); w = 0; }
  AMP_HOT inline void write(float x) {
    x = clampf(x, -1.f, 1.f);
    buf[w] = (int16_t)(x * 32767.f);
    if (++w >= N) w = 0;
  }
  AMP_HOT inline float at(int d) const {         // d=0: newest
    int i = w - 1 - d;
    if (i < 0) i += N;
    return (float)buf[i] * (1.f / 32767.f);
  }
  AMP_HOT inline float frac(float d) const {     // 1 <= d < N-3, Hermite
    const int i = (int)d;
    const float t = d - (float)i;
    return hermite(at(i - 1), at(i), at(i + 1), at(i + 2), t);
  }
};

// float delay carved out of a shared arena (used by the reverbs so plate and hall share one buffer)
struct ArenaDelay {
  float* buf = nullptr;
  int n = 1, w = 0;
  void attach(float* b, int len, bool zero = true) {
    buf = b; n = len < 4 ? 4 : len; w = 0;
    if (zero) for (int i = 0; i < n; ++i) buf[i] = 0.f;
  }
  AMP_HOT inline void write(float x) { buf[w] = x; if (++w >= n) w = 0; }
  AMP_HOT inline float at(int d) const { int i = w - 1 - d; if (i < 0) i += n; return buf[i]; }  // 0 <= d < n
  AMP_HOT inline float tail() const { return buf[w]; }                                          // oldest = delay n
  AMP_HOT inline float frac(float d) const {  // linear interpolation, 0 <= d < n-1
    const int i = (int)d;
    const float t = d - (float)i;
    return at(i) + t * (at(i + 1) - at(i));
  }
};

// =================================================================================================
// Noise gate: keyed by the CLEAN input (before boost/amp), gain applied after the amp (like a
// rack gate in the amp's loop): the amp's own hiss is gated by the guitar's playing envelope.
// =================================================================================================
struct NoiseGate {
  bool on = false;
  float thrOpen = 1e-3f, thrClose = 5e-4f, floorGain = 0.f;
  float env = 0.f, envDecay = 0.999f, gain = 1.f, cAtt = 0.1f, cRel = 0.001f;
  int holdN = 2400, hold = 0;
  bool open = true;
  void set(float thrDb, float releaseMs, float rangeDb, float fs) {
    thrOpen = dbToGain(thrDb);
    thrClose = dbToGain(thrDb - 6.f);                   // 6 dB hysteresis
    floorGain = dbToGain(-fabsf(rangeDb));
    envDecay = expf(-1.f / (0.010f * fs));              // 10 ms peak decay
    cAtt = msToCoef(0.5f, fs);
    cRel = msToCoef(releaseMs, fs);
    holdN = (int)(0.040f * fs);                          // 40 ms hold
  }
  AMP_HOT inline float key(float x) {                            // call once per sample with the clean input
    if (!on) return 1.f;
    const float a = fabsf(x);
    env = a > env ? a : env * envDecay;
    if (!open) {
      if (env > thrOpen) { open = true; hold = holdN; }
    } else if (env > thrClose) {
      hold = holdN;
    } else if (--hold <= 0) {
      open = false;
    }
    const float tgt = open ? 1.f : floorGain;
    gain += (tgt > gain ? cAtt : cRel) * (tgt - gain);
    return gain;
  }
  void reset() { env = 0.f; gain = 1.f; open = true; hold = 0; }
};

// =================================================================================================
// Compressor: feed-forward, log domain, soft knee, three detector characters
// =================================================================================================
struct Compressor {
  enum Mode : uint8_t { Studio = 0, Opto = 1, Fast = 2 };
  bool on = false;
  Mode mode = Studio;
  float thr = -24.f, slope = -0.75f, knee = 6.f, makeup = 0.f, mix = 1.f;
  float cDet = 0.01f, cAtt = 0.01f, cRel = 0.001f, cRelSlow = 0.0001f, pkDecay = 0.999f;
  float ms = 0.f, pk = 0.f, gr = 0.f, grSlow = 0.f;
  float lastGrDb = 0.f;                                   // for the UI meter
  void set(Mode m, float thrDb, float ratio, float attackMs, float releaseMs, float makeupDb, float mix01, float fs) {
    mode = m; thr = thrDb; slope = 1.f / clampf(ratio, 1.f, 50.f) - 1.f; makeup = makeupDb; mix = clampf(mix01, 0.f, 1.f);
    knee = (m == Fast) ? 2.f : 8.f;
    cDet = msToCoef(m == Studio ? 8.f : 3.f, fs);           // RMS window
    pkDecay = expf(-1.f / (0.002f * fs));
    cAtt = msToCoef(m == Opto ? 10.f : attackMs, fs);
    cRel = msToCoef(m == Opto ? 60.f : releaseMs, fs);
    cRelSlow = msToCoef(1500.f, fs);                        // opto two-stage release
  }
  inline float gainFor(float x) {
    float lvl;
    if (mode == Fast) { const float a = fabsf(x); pk = a > pk ? a : pk * pkDecay; lvl = ampToDb(pk + 1e-9f); }
    else { ms += cDet * (x * x - ms) + kDenorm; lvl = powToDb(ms + 1e-12f); }
    const float over = lvl - thr;
    float tgt;
    if (2.f * over <= -knee) tgt = 0.f;
    else if (2.f * over >= knee) tgt = slope * over;
    else { const float t = over + 0.5f * knee; tgt = slope * t * t / (2.f * knee); }
    gr += (tgt < gr ? cAtt : cRel) * (tgt - gr);
    float g = gr;
    if (mode == Opto) { grSlow += (tgt < grSlow ? cAtt : cRelSlow) * (tgt - grSlow); g = 0.5f * (gr + grSlow); }
    lastGrDb = g;
    return dbToGainFast(g + makeup);
  }
  AMP_HOT inline float tick(float x) {
    if (!on) return x;
    const float g = gainFor(x);
    return x * ((1.f - mix) + mix * g);
  }
  void reset() { ms = pk = gr = grSlow = 0.f; }
};

// =================================================================================================
// Wah: resonant TPT band-pass swept 350 Hz .. 2.2 kHz by expression pedal, envelope or LFO
// =================================================================================================
struct Wah {
  enum Mode : uint8_t { Pedal = 0, Auto = 1, Lfo_ = 2 };
  bool on = false;
  Mode mode = Pedal;
  float pos = 0.5f, q = 5.f, fMin = 350.f, fMax = 2200.f, sens = 0.5f, fs = 48000.f;
  float env = 0.f, cEnvA = 0.f, cEnvR = 0.f;
  Lfo lfo;
  Svf svf;
  void set(Mode m, float q_, float sens01, float lfoHz, float fs_) {
    mode = m; q = q_; sens = sens01; fs = fs_;
    cEnvA = msToCoef(4.f, fs); cEnvR = msToCoef(120.f, fs);
    lfo.setRate(lfoHz, fs);
  }
  // once per block: n = block length (advances the LFO / uses the envelope)
  AMP_HOT void control(int n) {
    float p = pos;
    if (mode == Auto) p = clampf(env * (2.f + 30.f * sens), 0.f, 1.f);
    else if (mode == Lfo_) { lfo.ph += lfo.inc * (float)n; while (lfo.ph >= 1.f) lfo.ph -= 1.f; p = 0.5f + 0.5f * sin2pi(lfo.ph); }
    const float fc = fMin * fastExp2(p * fastLog2(fMax / fMin));   // exponential fMin..fMax sweep
    svf.setFast(fc, q, fs);
  }
  AMP_HOT inline float tick(float x) {
    if (!on) return x;
    if (mode == Auto) { const float a = fabsf(x); env += (a > env ? cEnvA : cEnvR) * (a - env) + kDenorm; }
    svf.tick(x);
    return 0.5f * svf.bp + 0.15f * svf.lp;   // TPT bp peaks at Q: 0.5*Q = +8 dB at Q=5, plus a little body
  }
  void reset() { svf.reset(); env = 0.f; }
};

// =================================================================================================
// Boost in front of the preamp: Clean, Tight (TS-style mid hump, cut lows), Drive (+ ADAA soft clip)
// =================================================================================================
struct Boost {
  enum Mode : uint8_t { Off = 0, Clean = 1, Tight = 2, Drive = 3 };
  Mode mode = Off;
  float g = 1.f, outTrim = 1.f;
  Biquad hp, mid, lp;
  AdaaSoftclip clip;
  void set(Mode m, float gainDb, float toneHz, float fs) {
    mode = m; g = dbToGain(gainDb);
    hp.design(BQ::HP, m == Clean ? 40.f : 380.f, 0.6f, 0.f, fs);
    mid.design(BQ::Peak, 850.f, 0.8f, m == Clean ? 0.f : 6.f, fs);
    lp.design(BQ::LP, toneHz, 0.707f, 0.f, fs);
    outTrim = (m == Drive) ? 0.5f : 1.f;
  }
  AMP_HOT inline float tick(float x) {
    if (mode == Off) return x;
    float v = mid.tick(hp.tick(x)) * g;
    if (mode == Drive) v = clip.tick(2.f * v) * outTrim;
    return lp.tick(v);
  }
  void reset() { hp.reset(); mid.reset(); lp.reset(); clip.reset(); }
};

// =================================================================================================
// Studio EQ (after the amp): HP, low shelf, 2 peaking bands, high shelf, LP; bypassed bands cost 0
// =================================================================================================
struct StudioEq {
  struct Band { bool on = false; BQ type = BQ::Peak; float f = 1000.f, q = 0.7f, g = 0.f; };
  bool on = false;
  Band band[6];
  Biquad bq[6];
  StudioEq() {
    band[0].type = BQ::HP; band[0].f = 70.f;
    band[1].type = BQ::LowShelf; band[1].f = 120.f;
    band[2].type = BQ::Peak; band[2].f = 500.f; band[2].q = 0.9f;
    band[3].type = BQ::Peak; band[3].f = 2000.f; band[3].q = 1.2f;
    band[4].type = BQ::HighShelf; band[4].f = 4500.f;
    band[5].type = BQ::LP; band[5].f = 9000.f;
  }
  void design(float fs) {
    for (int i = 0; i < 6; ++i) bq[i].design(band[i].type, band[i].f, band[i].q, band[i].g, fs);
  }
  AMP_HOT inline float tick(float x) {
    if (!on) return x;
    for (int i = 0; i < 6; ++i) if (band[i].on) x = bq[i].tick(x);
    return x;
  }
  void reset() { for (auto& b : bq) b.reset(); }
};

// =================================================================================================
// Modulation: mono in -> stereo out
// =================================================================================================
struct Modulation {
  enum Type : uint8_t { Off = 0, Chorus = 1, Flanger = 2, Vibrato = 3, Phaser = 4, Tremolo = 5 };
  Type type = Off;
  float rate = 0.8f, depth = 0.5f, mix = 0.5f, fb = 0.f, fs = 48000.f;
  Lfo lfo;
  DelayF<4096> line;                     // 85 ms
  OnePole wetLp;
  float fbState = 0.f;
  // phaser
  float apA[2] = {0.f, 0.f}, apZ[2][6] = {}, phFb[2] = {0.f, 0.f};
  void set(Type t, float rateHz, float depth01, float mix01, float feedback, float fs_) {
    if (t != type) { line.clear(); fbState = 0.f; memset(apZ, 0, sizeof(apZ)); phFb[0] = phFb[1] = 0.f; }
    type = t; rate = rateHz; depth = clampf(depth01, 0.f, 1.f); mix = clampf(mix01, 0.f, 1.f);
    fb = clampf(feedback, -0.95f, 0.95f); fs = fs_;
    lfo.setRate(rate, fs);
    wetLp.setHz(t == Chorus ? 7000.f : 14000.f, fs);
  }
  // once per block (phaser coefficient update, LFO phase is read per sample elsewhere)
  AMP_HOT void control() {
    if (type != Phaser) return;
    for (int c = 0; c < 2; ++c) {
      float ph = lfo.ph + (c ? 0.25f : 0.f);
      if (ph >= 1.f) ph -= 1.f;
      const float m = 0.5f + 0.5f * sin2pi(ph);
      const float f = 180.f * fastExp2(m * depth * 3.4880245f);   // 180 * 10^(1.05 m d): 180 Hz .. ~2 kHz
      const float t = fastTanPi(f / fs);
      apA[c] = (t - 1.f) / (t + 1.f);
    }
  }
  AMP_HOT inline void tick(float x, float& L, float& R) {
    if (type == Off) { L = R = x; return; }
    const float ph = lfo.tick();
    float ph2 = ph + 0.25f; if (ph2 >= 1.f) ph2 -= 1.f;
    switch (type) {
      case Chorus: case Vibrato: {
        line.write(x);
        const float base = (type == Chorus ? 0.012f : 0.005f) * fs;
        const float dep = (type == Chorus ? 0.004f : 0.003f) * fs * depth;
        float ph3 = ph + 0.5f; if (ph3 >= 1.f) ph3 -= 1.f;
        const float wl = wetLp.lp(line.frac(base + dep * (0.5f + 0.5f * sin2pi(ph))));
        const float wr = line.frac(base + dep * (0.5f + 0.5f * sin2pi(ph3)));
        if (type == Vibrato) { L = wl; R = wr; }
        else { L = (1.f - 0.5f * mix) * x + mix * wl; R = (1.f - 0.5f * mix) * x + mix * wr; }
      } break;
      case Flanger: {
        line.write(x + fb * fbState);
        const float base = 0.0007f * fs, dep = 0.0045f * fs * depth;
        const float wl = line.frac(1.f + base + dep * (0.5f + 0.5f * sin2pi(ph)));
        const float wr = line.frac(1.f + base + dep * (0.5f + 0.5f * sin2pi(ph2)));
        fbState = wl;
        L = (1.f - 0.5f * mix) * x + mix * wl; R = (1.f - 0.5f * mix) * x + mix * wr;
      } break;
      case Phaser: {
        float out[2];
        for (int c = 0; c < 2; ++c) {
          float v = x + fb * phFb[c];
          const float a = apA[c];
          for (int s = 0; s < 6; ++s) { const float y = a * v + apZ[c][s]; apZ[c][s] = v - a * y + kDenorm; v = y; }
          phFb[c] = v;
          out[c] = (1.f - 0.5f * mix) * x + mix * v;
        }
        L = out[0]; R = out[1];
      } break;
      default: {  // Tremolo, stereo (R is 90 deg behind -> auto-pan feel at depth 1)
        const float gl = 1.f - depth * (0.5f + 0.5f * sin2pi(ph));
        const float gr = 1.f - depth * (0.5f + 0.5f * sin2pi(ph2));
        L = x * gl; R = x * gr;
      } break;
    }
  }
};

// =================================================================================================
// Stereo delay (16-bit storage). kMax samples per channel (1.0 s at 48 kHz by default).
// =================================================================================================
template <int kMax>
struct StereoDelay {
  enum Mode : uint8_t { Digital = 0, Tape = 1, Analog = 2 };
  bool on = false, pingpong = true;
  Mode mode = Digital;
  float timeTgt = 0.375f * 48000.f, timeSm = 0.375f * 48000.f, cTime = 0.0005f;
  float fb = 0.35f, mix = 0.3f, modDepth = 0.f, duck = 0.f, fs = 48000.f, satDrive = 1.f;
  float env = 0.f, cEnvA = 0.f, cEnvR = 0.f;
  Lfo wow, flutter;
  OnePole lpL, lpR, hpL, hpR;
  float lastL = 0.f, lastR = 0.f;
  DelayI16<kMax> L, R;
  void clear() { L.clear(); R.clear(); lastL = lastR = 0.f; }
  void set(Mode m, float timeMs, float feedback, float mix01, float mod01, float hiCutHz, float loCutHz,
           float duck01, bool ping, float fs_) {
    fs = fs_; mode = m; pingpong = ping;
    timeTgt = clampf(timeMs * 0.001f * fs, 8.f, (float)(kMax - 8));
    fb = clampf(feedback, 0.f, 0.98f); mix = clampf(mix01, 0.f, 1.f); duck = clampf(duck01, 0.f, 1.f);
    modDepth = clampf(mod01, 0.f, 1.f) * (m == Digital ? 0.0004f : 0.0025f) * fs;   // samples of excursion
    float lc = hiCutHz;
    if (m == Tape) lc = lc > 5500.f ? 5500.f : lc;
    if (m == Analog) lc = lc > 3200.f ? 3200.f : lc;
    lpL.setHz(lc, fs); lpR.setHz(lc, fs); hpL.setHz(loCutHz, fs); hpR.setHz(loCutHz, fs);
    wow.setRate(0.55f, fs); flutter.setRate(6.3f, fs);
    cTime = msToCoef(120.f, fs);                  // tape-like glide when the time changes
    cEnvA = msToCoef(5.f, fs); cEnvR = msToCoef(250.f, fs);
    satDrive = (m == Digital) ? 1.f : 1.4f;
  }
  AMP_HOT inline void tick(float inL, float inR, float& outL, float& outR) {
    if (!on && lastL == 0.f && lastR == 0.f) { outL = inL; outR = inR; return; }
    timeSm += cTime * (timeTgt - timeSm);
    float d = timeSm;
    if (modDepth > 0.f) d += modDepth * (0.7f * sin2pi(wow.tick()) + 0.3f * sin2pi(flutter.tick()));
    d = clampf(d, 2.f, (float)(kMax - 4));
    float wl = L.frac(d), wr = R.frac(pingpong ? d : d * 1.0123f);   // tiny offset widens "stereo" mode
    // feedback conditioning
    float fl = lpL.lp(hpL.hp(wl)) * fb, fr = lpR.lp(hpR.hp(wr)) * fb;
    if (mode != Digital) { fl = softclip(fl * satDrive) / satDrive; fr = softclip(fr * satDrive) / satDrive; }
    const float sendL = on ? inL : 0.f, sendR = on ? inR : 0.f;   // off: let the echoes ring out
    if (pingpong) { L.write(0.5f * (sendL + sendR) + fr); R.write(fl); }
    else { L.write(sendL + fl); R.write(sendR + fr); }
    lastL = wl; lastR = wr;
    if (fabsf(wl) < 1e-5f && fabsf(wr) < 1e-5f && !on) { lastL = lastR = 0.f; }
    float wet = mix;
    if (duck > 0.f) {
      const float a = 0.5f * (fabsf(inL) + fabsf(inR));
      env += (a > env ? cEnvA : cEnvR) * (a - env) + kDenorm;
      wet *= 1.f - duck * clampf(env * 8.f, 0.f, 1.f);
    }
    outL = inL + wet * wl;
    outR = inR + wet * wr;
  }
};

// =================================================================================================
// Reverbs share one float arena (kArena floats); only one is active at a time.
// =================================================================================================
struct Allpass {               // Schroeder/lattice allpass on an arena delay: v = x + g*d; y = d - g*v
  ArenaDelay d;
  float g = 0.5f;
  AMP_HOT inline float tick(float x) { const float z = d.tail(); const float v = x + g * z; d.write(v); return z - g * v; }
};

// Dattorro plate (1997). Lengths are the paper's (29761 Hz) scaled to fs * size.
struct PlateReverb {
  static int arenaNeeded(float fs, float size) {
    const float k = fs / 29761.f * size;
    const int lens[] = {142, 107, 379, 277, 672 + 32, 4453, 1800, 3720, 908 + 32, 4217, 2656, 3163};
    int n = 0;
    for (int l : lens) n += (int)(l * k) + 4;
    return n + (int)(0.25f * fs) + 4;       // + up to 250 ms pre-delay
  }
  float fs = 48000.f, decay = 0.5f, damp = 0.3f, bw = 0.9995f, exc = 16.f, k = 1.f;
  ArenaDelay pre;
  int preLen = 1;
  float bwState = 0.f, dampL = 0.f, dampR = 0.f, fbL = 0.f, fbR = 0.f;
  Allpass in1, in2, in3, in4;
  ArenaDelay apL1, apR1;      // modulated tank allpasses (excursion)
  ArenaDelay dL1, dL2, dR1, dR2;
  Allpass apL2, apR2;
  float lenApL1 = 0.f, lenApR1 = 0.f;
  Lfo lfoL, lfoR;
  int tap[14];
  void init(float* arena, float fs_, float size, bool zero = true) {
    fs = fs_; k = fs / 29761.f * size;
    float* p = arena;
    auto take = [&](ArenaDelay& d, int len) { d.attach(p, len, zero); p += d.n; };
    take(pre, (int)(0.25f * fs) + 4);
    take(in1.d, (int)(142 * k)); take(in2.d, (int)(107 * k)); take(in3.d, (int)(379 * k)); take(in4.d, (int)(277 * k));
    in1.g = in2.g = 0.75f; in3.g = in4.g = 0.625f;
    lenApL1 = 672.f * k; lenApR1 = 908.f * k;
    take(apL1, (int)(lenApL1 + 32.f * k) + 2); take(apR1, (int)(lenApR1 + 32.f * k) + 2);
    take(dL1, (int)(4453 * k)); take(apL2.d, (int)(1800 * k)); take(dL2, (int)(3720 * k));
    take(dR1, (int)(4217 * k)); take(apR2.d, (int)(2656 * k)); take(dR2, (int)(3163 * k));
    const int t[14] = {266, 2974, 1913, 1996, 1990, 187, 1066, 353, 3627, 1228, 2673, 2111, 335, 121};
    for (int i = 0; i < 14; ++i) tap[i] = (int)(t[i] * k);
    lfoL.setRate(1.0f, fs); lfoR.setRate(0.77f, fs); lfoR.ph = 0.25f;
    bwState = dampL = dampR = fbL = fbR = 0.f;
  }
  void set(float decay01, float damping01, float predelayMs, float bandwidthHz, float mod01) {
    decay = clampf(decay01, 0.f, 0.97f);
    damp = clampf(damping01, 0.f, 0.95f);
    preLen = (int)clampf(predelayMs * 0.001f * fs, 0.f, (float)(pre.n - 2));
    bw = 1.f - expf(-kTwoPi * clampf(bandwidthHz, 500.f, 0.45f * fs) / fs);
    exc = clampf(mod01, 0.f, 1.f) * 16.f * k;
    apL2.g = apR2.g = -clampf(decay + 0.15f, 0.25f, 0.5f);   // decay diffusion 2 (paper: +0.5 sign convention)
  }
  AMP_HOT inline void tick(float x, float& outL, float& outR) {
    pre.write(x);
    float v = preLen > 0 ? pre.at(preLen) : x;
    bwState += bw * (v - bwState) + kDenorm;
    v = in4.tick(in3.tick(in2.tick(in1.tick(bwState))));
    // left tank
    {
      const float dlen = lenApL1 + exc * sin2pi(lfoL.tick());
      const float z = apL1.frac(dlen);
      const float u = v + decay * fbR;
      const float w = u - 0.7f * z;          // decay diffusion 1 = 0.70
      apL1.write(w);
      dL1.write(z + 0.7f * w);
      dampL += (1.f - damp) * (dL1.tail() - dampL) + kDenorm;
      dL2.write(apL2.tick(dampL * decay));
    }
    {
      const float dlen = lenApR1 + exc * sin2pi(lfoR.tick());
      const float z = apR1.frac(dlen);
      const float u = v + decay * fbL;
      const float w = u - 0.7f * z;
      apR1.write(w);
      dR1.write(z + 0.7f * w);
      dampR += (1.f - damp) * (dR1.tail() - dampR) + kDenorm;
      dR2.write(apR2.tick(dampR * decay));
    }
    fbL = dL2.tail();
    fbR = dR2.tail();
    // output taps (Dattorro table 2)
    outL = 0.6f * (dR1.at(tap[0]) + dR1.at(tap[1]) - apR2.d.at(tap[2]) + dR2.at(tap[3]) - dL1.at(tap[4]) -
                   apL2.d.at(tap[5]) - dL2.at(tap[6]));
    outR = 0.6f * (dL1.at(tap[7]) + dL1.at(tap[8]) - apL2.d.at(tap[9]) + dL2.at(tap[10]) - dR1.at(tap[11]) -
                   apR2.d.at(tap[12]) - dR2.at(tap[13]));
  }
};

// 8-line FDN hall / room
struct HallReverb {
  static constexpr int kN = 8;
  static int arenaNeeded(float fs, float size) {
    int n = 0;
    for (int i = 0; i < kN; ++i) n += (int)(baseLen(i) * size * fs / 48000.f) + 40;
    return n + 4 * 700 + (int)(0.25f * fs) + 16;
  }
  static float baseLen(int i) { static const float L[kN] = {1777, 1949, 2129, 2293, 2467, 2647, 2819, 3001}; return L[i]; }
  float fs = 48000.f;
  ArenaDelay pre, line[kN];
  Allpass diff[4];
  float lenF[kN], g[kN], p[kN], lp[kN];
  int preLen = 0;
  float bwState = 0.f, bw = 1.f, modExc = 0.f;
  Lfo lfo[2];
  void init(float* arena, float fs_, float size, bool zero = true) {
    fs = fs_;
    float* q = arena;
    auto take = [&](ArenaDelay& d, int len) { d.attach(q, len, zero); q += d.n; };
    take(pre, (int)(0.25f * fs) + 4);
    const int dl[4] = {142, 107, 379, 277};
    for (int i = 0; i < 4; ++i) { take(diff[i].d, (int)(dl[i] * fs / 29761.f * (0.6f + 0.4f * size))); diff[i].g = i < 2 ? 0.75f : 0.625f; }
    for (int i = 0; i < kN; ++i) { lenF[i] = baseLen(i) * size * fs / 48000.f; take(line[i], (int)lenF[i] + 36); lp[i] = 0.f; }
    lfo[0].setRate(0.31f, fs); lfo[1].setRate(0.43f, fs); lfo[1].ph = 0.5f;
    bwState = 0.f;
  }
  // rt60 in seconds; hfRatio = RT60(high)/RT60(low) in (0.1, 1]
  void set(float rt60, float hfRatio, float predelayMs, float bandwidthHz, float mod01) {
    rt60 = clampf(rt60, 0.2f, 20.f);
    hfRatio = clampf(hfRatio, 0.1f, 1.f);
    const float rtHf = rt60 * hfRatio;
    for (int i = 0; i < kN; ++i) {
      g[i] = powf(10.f, -3.f * lenF[i] / (rt60 * fs));
      const float r = powf(10.f, -3.f * lenF[i] / fs * (1.f / rtHf - 1.f / rt60));   // extra HF attenuation
      p[i] = (1.f - r) / (1.f + r);                                                 // one-pole LP pole
    }
    preLen = (int)clampf(predelayMs * 0.001f * fs, 0.f, (float)(pre.n - 2));
    bw = 1.f - expf(-kTwoPi * clampf(bandwidthHz, 500.f, 0.45f * fs) / fs);
    modExc = clampf(mod01, 0.f, 1.f) * 12.f * fs / 48000.f;
  }
  AMP_HOT inline void tick(float x, float& outL, float& outR) {
    pre.write(x);
    float v = preLen > 0 ? pre.at(preLen) : x;
    bwState += bw * (v - bwState) + kDenorm;
    v = diff[3].tick(diff[2].tick(diff[1].tick(diff[0].tick(bwState))));
    float o[kN];
    const float m0 = modExc * sin2pi(lfo[0].tick()), m1 = modExc * sin2pi(lfo[1].tick());
    for (int i = 0; i < kN; ++i) {
      float d = lenF[i];
      if (i == 0) d += m0; else if (i == 3) d += m1;
      float y = (i == 0 || i == 3) ? line[i].frac(d) : line[i].at((int)lenF[i]);
      lp[i] = (1.f - p[i]) * y + p[i] * lp[i] + kDenorm;   // HF damping
      o[i] = lp[i] * g[i];
    }
    // output taps before mixing
    outL = 0.35f * (o[0] - o[1] + o[2] - o[3] + o[4] - o[5] + o[6] - o[7]);
    outR = 0.35f * (o[0] + o[1] - o[2] - o[3] + o[4] + o[5] - o[6] - o[7]);
    // fast Hadamard 8 (orthogonal after 1/sqrt(8))
    for (int h = 1; h < kN; h <<= 1)
      for (int i = 0; i < kN; i += 2 * h)
        for (int j = i; j < i + h; ++j) { const float a = o[j], b = o[j + h]; o[j] = a + b; o[j + h] = a - b; }
    const float s = 0.35355339f;
    for (int i = 0; i < kN; ++i) line[i].write(o[i] * s + ((i & 1) ? -v : v) * 0.5f);
  }
};

template <int kArena>
struct Reverb {
  enum Type : uint8_t { Off = 0, Plate = 1, Hall = 2, Room = 3 };
  // Changing type or size needs a new arena layout and a cleared arena (~170 KB). Clearing it in one go
  // takes ~0.4 ms, longer than an audio block, so a real-time rebuild is spread out:
  //   phase 1: the old tail fades out over 5 ms;  phase 2: kClearChunk floats are cleared per service()
  //   call (once per block);  then the new layout is built on the zeroed arena (cheap) and runs.
  // The tail is cut on a type/size change only; mix / decay / tone / pre-delay changes keep it.
  static constexpr int kClearChunk = 4096;
  Type type = Off, built = Off, req = Off, pendT = Off;
  float builtSize = -1.f, pendSize = 1.f, fs = 48000.f, mix = 0.25f;
  float wg = 1.f, wgStep = 0.f;
  float sDecay = 0.5f, sDamp = 0.3f, sPre = 0.f, sMod = 0.f;
  uint8_t phase = 0;                // 0 running, 1 fading the old tail, 2 clearing the arena
  int clrPos = 0;
  bool tailActive = false;
  float arena[kArena];
  PlateReverb plate;
  HallReverb hall;

  // immediate = true: build now (startup, tests). false: real-time rebuild as described above.
  void configure(Type t, float size, float fs_, bool immediate = true) {
    fs = fs_; req = t;
    if (t == Off) { type = Off; return; }
    size = clampf(size, 0.3f, 1.5f);
    if (t == Plate) size = clampf(size, 0.3f, 1.0f);
    if (t == Room) size = clampf(size * 0.35f, 0.15f, 0.5f);
    // never overrun the arena: shrink the room until it fits (pre-delay memory does not scale with size)
    auto need = [&](float sz) { return (t == Plate) ? PlateReverb::arenaNeeded(fs, sz) : HallReverb::arenaNeeded(fs, sz); };
    while (need(size) > kArena && size > 0.1f) size *= 0.97f;
    const bool same = (t == built && fabsf(size - builtSize) <= 1e-3f);
    if (phase == 0 && same) { type = t; return; }
    pendT = t; pendSize = size;
    if (immediate) { memset(arena, 0, sizeof(arena)); build(); return; }
    if (phase == 0) {
      if (built != Off && (type != Off || tailActive)) { phase = 1; wg = 1.f; wgStep = 1.f / (0.005f * fs); }
      else startClear();
    }                               // phase 1/2 already running: it picks up the new pendT / pendSize
  }
  void set(float decay01, float damping01, float predelayMs, float mix01, float mod01) {
    mix = clampf(mix01, 0.f, 1.f);
    sDecay = decay01; sDamp = damping01; sPre = predelayMs; sMod = mod01;
    if (phase == 0) applySet();
  }
  bool rebuilding() const { return phase != 0; }
  // once per audio block, outside the per-sample loop
  AMP_HOT AMP_NO_LIBCALL void service() {
    if (phase != 2) return;
    int n = kArena - clrPos;
    if (n > kClearChunk) n = kClearChunk;
    float* p = arena + clrPos;          // plain loop, not memset(): the libc one lives in flash on the RP2350
    for (int i = 0; i < n; ++i) p[i] = 0.f;
    clrPos += n;
    if (clrPos >= kArena) build();
  }
  AMP_HOT inline void tick(float inL, float inR, float& outL, float& outR) {
    outL = inL; outR = inR;
    if (phase == 2 || built == Off) return;
    if (type == Off && !tailActive && phase == 0) return;
    const float x = (type == Off) ? 0.f : 0.5f * (inL + inR);
    float wl, wr;
    if (built == Plate) plate.tick(x, wl, wr); else hall.tick(x, wl, wr);
    float g = mix;
    if (phase == 1) {
      wg -= wgStep;
      if (wg <= 0.f) { startClear(); return; }
      g *= wg;
    }
    outL += g * wl; outR += g * wr;
    tailActive = (type != Off) || fabsf(wl) + fabsf(wr) > 1e-6f;
  }

 private:
  void startClear() { phase = 2; clrPos = 0; built = Off; tailActive = false; }
  void build() {                    // arena must be zero
    if (pendT == Plate) plate.init(arena, fs, pendSize, false); else hall.init(arena, fs, pendSize, false);
    built = pendT; builtSize = pendSize; phase = 0; tailActive = false;
    type = (req == Off) ? Off : pendT;
    applySet();
  }
  void applySet() {
    if (built == Plate) plate.set(0.2f + 0.77f * sDecay, sDamp, sPre, 9000.f, sMod);
    else if (built == Hall || built == Room)
      hall.set((built == Room ? 0.3f : 0.8f) + (built == Room ? 1.2f : 7.f) * sDecay * sDecay, 1.f - 0.85f * sDamp,
               sPre, 10000.f, sMod);
  }
};

// =================================================================================================
// Output: stereo-linked peak limiter (instant attack, smooth release) + soft ceiling
// =================================================================================================
struct Limiter {
  float ceil = 0.891f, env = 0.f, cRel = 0.001f, gain = 1.f;
  float lastGrDb = 0.f;
  void set(float ceilingDb, float releaseMs, float fs) { ceil = dbToGain(ceilingDb); cRel = msToCoef(releaseMs, fs); }
  AMP_HOT inline void tick(float& L, float& R) {
    const float pk = fabsf(L) > fabsf(R) ? fabsf(L) : fabsf(R);
    env = pk > env ? pk : env + cRel * (pk - env) + kDenorm;
    const float tgt = env > ceil ? ceil / env : 1.f;
    gain = tgt < gain ? tgt : gain + cRel * (tgt - gain);
    L *= gain; R *= gain;            // instant attack: |L|,|R| <= ceil by construction (env >= peak)
    L = clampf(L, -0.999f, 0.999f); R = clampf(R, -0.999f, 0.999f);
    lastGrDb = gain < 1.f ? ampToDb(gain) : 0.f;
  }
};

// TPDF dither + float -> left-justified 24-bit in a 32-bit I2S slot
struct Dither {
  uint32_t s = 0x12345678u;
  inline uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
  inline int32_t toI2S24(float x) {
    const float lsb = 1.f / 8388608.f;
    const float d = ((float)(next() >> 8) - (float)(next() >> 8)) * (lsb / 16777216.f);
    float v = clampf(x + d, -1.f, 0.99999988f);
    return (int32_t)(v * 8388608.f) * 256;   // multiply, not <<, to avoid UB on negatives
  }
};

}  // namespace ampfx
