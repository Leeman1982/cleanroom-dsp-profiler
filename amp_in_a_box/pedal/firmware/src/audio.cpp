// audio.cpp - the signal chain, split over both cores as a two-stage pipeline.
//
//   core 1 (thread mode, nothing else runs there)         core 0 (SIO doorbell interrupt, preempts the UI)
//   ------------------------------------------------      ------------------------------------------------
//   read 16 frames (blocks until the ADC delivers)
//   half A: DC block, gate key, wah, comp (pre), boost,
//           amp voice + cab  -> mid[n&1], dry[n&1]
//   wait until core 0 has finished block n-1
//   ring core 0 for block n  ------------------------->   half B on block n: EQ, comp (post), modulation,
//   write out[(n-1)&1] to the DAC (+ fades, dither)        delay, reverb, master, soft bypass, limiter
//                                                          -> out[n&1]
//
// Cost: one extra block (333 us) of latency. Why: estimated per-sample cost of the whole chain on one
// Cortex-M33 core is 72-93 % of a 307.2 MHz core before any I/O and UI (pedal/bench). Split, the halves are
// ~53 % (A) and ~40 % (B). Half B runs in an interrupt so nothing in the UI (OLED I2C transfers, USB serial)
// can delay it; the UI only gets core 0's leftover time.
//
// Every DSP function on the per-sample path is tagged AMP_HOT and placed in SRAM (".time_critical.*" is
// copied to RAM by the arduino-pico linker script): from XIP flash it would thrash the 16 KB XIP cache.
// applyA/applyB (scene changes) stay in flash; their first run after a while costs XIP cache misses.
#define AMP_HOT __attribute__((section(".time_critical.amp")))
#include <Arduino.h>
#include <I2S.h>
#include <math.h>
#include <hardware/irq.h>
#include <hardware/structs/m33.h>
#include <hardware/sync.h>
#include <pico/multicore.h>
#include "pedal_chain.hpp"
#include "board.h"
#include "clocks.h"
#include "shared.h"

namespace {

constexpr int kBlock = 16;        // frames per DSP block (333 us at 48 kHz)
constexpr int kBuffers = 6;       // DMA buffers per direction
constexpr int kPrime = 1;         // silent blocks queued before the first real one: slack for a late block
constexpr float kInScale = 1.f / 2147483648.f;

// ~385 KB: 1 s stereo delay (int16), 42000-float reverb arena, 2 amp engines with 256-tap cab IR.
pedal::Chain<48000, 42000, 256> g_chain;
static_assert(kBlock == decltype(g_chain)::kBlk, "the pipeline hands over one chain block at a time");
I2S g_i2s(INPUT_PULLUP);          // INPUT_PULLUP = duplex (one PIO SM drives BCLK/LRCK, DOUT and reads DIN)

// ---- core 1 -> core 0 handoff. Slot n&1 is written by core 1 in block n and read by core 0 while core 1
//      works on block n+1; core 1 does not touch slot n&1 again (block n+2) before core 0 reported block n.
float s_mid[2][kBlock], s_dry[2][kBlock];
float s_outL[2][kBlock], s_outR[2][kBlock];
volatile uint32_t s_reqSeq = 0, s_doneSeq = 0;
int s_bell = -1;

// per-core load meter: busy time / block period, averaged and peak over 256 blocks (85 ms)
struct Load {
  uint32_t sum = 0, max = 0, n = 0;
  float avg = 0.f, peak = 0.f;
  inline void add(uint32_t us, float periodUs) {
    sum += us;
    if (us > max) max = us;
    if (++n == 256) { avg = (float)sum / (256.f * periodUs); peak = (float)max / periodUs; sum = max = n = 0; }
  }
};
float s_periodUs = 333.33f;

// ---- core 1 state
pedal::Patch s_patchA;
pedal::LiveCtl s_liveA;
uint32_t s_seenA = 0;
bool s_needApplyA = false;
uint32_t s_n = 0;
ampfx::Dither s_dither;
float s_gain = 0.f;               // output fade (boot / mute requests)
uint32_t s_bootBlocks = 0;
float s_inPk = 0.f, s_outPk = 0.f;
Load s_ldA, s_ldPipe;

// ---- core 0 state (doorbell interrupt only)
pedal::Patch s_patchB;
pedal::LiveCtl s_liveB;
uint32_t s_seenB = 0;
Load s_ldB;

// one block (16 frames, L/R interleaved) in or out. The library calls do not block; spin until done.
void __not_in_flash_func(ioWait)(int32_t* buf, bool input) {
  uint8_t* p = reinterpret_cast<uint8_t*>(buf);
  size_t done = 0;
  const size_t want = 2 * kBlock * sizeof(int32_t);
  while (done < want) done += input ? g_i2s.read(p + done, want - done) : g_i2s.write(p + done, want - done);
}

int clampVoice(int v) { return v < ampbox_presets::kNumVoices ? v : ampbox_presets::kNumVoices - 1; }

// Flush denormals to zero on this core: FPSCR for thread mode, FPDSCR for interrupt handlers (an exception
// entry with FP context loads FPSCR from FPDSCR). Filter/reverb states decay into denormals on silence.
void fpuFlushToZero() {
  uint32_t f;
  asm volatile("vmrs %0, fpscr" : "=r"(f));
  f |= 1u << 24;                  // FZ
  asm volatile("vmsr fpscr, %0" : : "r"(f));
  m33_hw->fpdscr |= 1u << 24;
}

// core 0: half B of block s_reqSeq. Highest NVIC priority on core 0; shares SIO_IRQ_BELL with arduino-pico's
// idleOtherCore() doorbell, so it checks its own bell first.
void __not_in_flash_func(dspBellIsr)() {
  if (s_bell < 0 || !multicore_doorbell_is_set_current_core((uint)s_bell)) return;
  multicore_doorbell_clear_current_core((uint)s_bell);
  const uint32_t n = s_reqSeq;
  if (n == s_doneSeq) return;
  __dmb();
  const uint32_t t0 = time_us_32();
  if (fetchPatch(s_patchB, s_liveB, s_seenB)) g_chain.applyB(s_patchB, s_liveB);
  const int k = (int)(n & 1u);
  g_chain.blockB(s_mid[k], s_dry[k], s_outL[k], s_outR[k]);
  s_ldB.add(time_us_32() - t0, s_periodUs);
  __dmb();
  s_doneSeq = n;
}

}  // namespace

int audioNumVoices() { return ampbox_presets::kNumVoices; }
const char* audioVoiceName(int v) { return ampbox_presets::kVoices[clampVoice(v)].name; }
bool audioVoiceExperimental(int v) { return ampbox_presets::kVoices[clampVoice(v)].flags & ampbox_presets::kVoiceExperimental; }

// core 0, from setup(), before core 1 starts the audio
bool audioCore0Begin() {
  fpuFlushToZero();
  s_bell = multicore_doorbell_claim_unused(0b11, false);
  if (s_bell < 0) return false;
  const uint irq = multicore_doorbell_irq_num((uint)s_bell);
  irq_add_shared_handler(irq, dspBellIsr, PICO_SHARED_IRQ_HANDLER_HIGHEST_ORDER_PRIORITY);
  irq_set_priority(irq, PICO_HIGHEST_IRQ_PRIORITY);
  irq_set_enabled(irq, true);
  return true;
}

// core 1
bool audioBegin() {
  fpuFlushToZero();
  const float fs = clk::sampleRate();
  s_periodUs = 1e6f * (float)kBlock / fs;
  g_chain.init(fs);
  while (!fetchPatch(s_patchA, s_liveA, s_seenA)) tight_loop_contents();   // core 0 publishes the boot scene
  g_chain.apply(s_patchA, s_liveA);   // first apply builds everything at once (output is still muted)
  s_seenB = s_seenA;                  // core 0's half was just applied with the same scene
  s_patchB = s_patchA; s_liveB = s_liveA;
  g_i2s.setBCLK(board::kI2sBclk);
  g_i2s.setDOUT(board::kI2sDout);
  g_i2s.setDIN(board::kI2sDin);
  g_i2s.setBitsPerSample(32);
  g_i2s.setFrequency(clk::sampleRateInt());
  g_i2s.setBuffers(kBuffers, kBlock * 2);     // words per buffer: 16 frames x (L, R)
  if (!g_i2s.begin()) return false;
  int32_t zero[2 * kBlock] = {};
  for (int i = 0; i < kPrime; ++i) ioWait(zero, false);
  g_audioUp = 1;
  return true;
}

// own RAM section: a plain function may not share a section with the inline (COMDAT) DSP functions
void __not_in_flash_func(audioLoop)() {
  const uint32_t n = ++s_n;
  const int k = (int)(n & 1u);
  float* in = s_dry[k];

  // ---- input: PCM1808, 24-bit left-justified in a 32-bit slot (I2S framing). One block per call: the I2S
  //      library is in flash, and the UI on core 0 shares the XIP cache; per-sample calls would add up.
  int32_t io[2 * kBlock];
  ioWait(io, true);
  for (int i = 0; i < kBlock; ++i) {
    const int32_t l = io[2 * i], r = io[2 * i + 1];
    float x;
    if (board::kInputChannel == 0) x = (float)l * kInScale;
    else if (board::kInputChannel == 1) x = (float)r * kInScale;
    else x = 0.5f * ((float)l + (float)r) * kInScale;
    in[i] = x;
    const float a = fabsf(x);
    if (a > s_inPk) s_inPk = a;
  }
  const uint32_t t0 = time_us_32();

  // ---- control: new scene / live values from core 0 (a voice change asked for during a voice dip is
  //      retried every block until the chain accepts it)
  if (fetchPatch(s_patchA, s_liveA, s_seenA)) s_needApplyA = true;
  if (s_needApplyA) {
    g_chain.applyA(s_patchA, s_liveA);
    s_needApplyA = clampVoice(s_patchA.pre.voice) != g_chain.voice();
  }

  // ---- half A
  g_chain.blockA(in, s_mid[k]);
  const uint32_t tA = time_us_32();
  s_ldA.add(tA - t0, s_periodUs);

  // ---- hand block n to core 0 once it has finished block n-1 (whose output is written below)
  while ((int32_t)(s_doneSeq - (n - 1u)) < 0) tight_loop_contents();
  __dmb();
  s_reqSeq = n;
  __dmb();
  multicore_doorbell_set_other_core((uint)s_bell);

  // ---- output of block n-1: boot fade-in (after 150 ms, lets the codecs settle) and mute requests
  const float* oL = s_outL[k ^ 1];
  const float* oR = s_outR[k ^ 1];
  const bool wantOn = !g_muteReq && ++s_bootBlocks > 450;
  const float step = 1.f / (0.005f * 48000.f);
  for (int i = 0; i < kBlock; ++i) {
    s_gain += wantOn ? (s_gain < 1.f ? step : 0.f) : (s_gain > 0.f ? -step : 0.f);
    s_gain = ampfx::clampf(s_gain, 0.f, 1.f);
    const float L = oL[i] * s_gain, R = oR[i] * s_gain;
    const float a = fabsf(L) > fabsf(R) ? fabsf(L) : fabsf(R);
    if (a > s_outPk) s_outPk = a;
    io[2 * i] = s_dither.toI2S24(L);
    io[2 * i + 1] = s_dither.toI2S24(R);
  }
  g_muted = (s_gain <= 0.f) ? 1 : 0;
  const uint32_t busy = time_us_32() - t0;   // includes the wait for core 0: the pipeline's real headroom

  // ---- PCM5102A, 24-bit + TPDF dither, left-justified in 32 bits
  ioWait(io, false);

  // ---- meters
  s_ldPipe.add(busy, s_periodUs);
  if ((float)busy > s_periodUs) g_meters.overruns = g_meters.overruns + 1;
  g_meters.load = s_ldPipe.avg;
  g_meters.loadPeak = s_ldPipe.peak;
  g_meters.loadA = s_ldA.avg;
  g_meters.loadB = s_ldB.avg;      // written by core 0, read here: a torn float is impossible (32-bit word)
  if (s_inPk > g_meters.inPeak) g_meters.inPeak = s_inPk;
  if (s_outPk > g_meters.outPeak) g_meters.outPeak = s_outPk;
  if (s_inPk > 0.98f) g_meters.inClip = 1;
  s_inPk = s_outPk = 0.f;
  g_meters.compGrDb = g_chain.compGrDb();
  g_meters.limGrDb = g_chain.limGrDb();
  g_meters.gateOpen = g_chain.gateOpen();
  g_meters.fading = g_chain.fading();
  g_meters.voice = (uint8_t)g_chain.voice();
  g_meters.blocks = g_meters.blocks + 1;
}
