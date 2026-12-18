// pedal_chain.hpp - the complete preamp-pedal signal chain (host-testable, MCU-ready).
//
//   in -> DC block -> [gate key] -> wah -> comp(pre) -> boost -> PREAMP (ampbox voice; a voice change dips
//   8 ms out / 8 ms in, delay + reverb tails carry on) -> gate gain -> level match -> studio EQ -> comp(post)
//   -> modulation (mono -> stereo) -> stereo delay -> reverb -> master -> limiter -> out L/R
//
// Threading model: apply() and process() are called from the SAME (audio) core: apply() once per block
// with the latest Patch/LiveCtl snapshot, then process() for that block. apply() only recomputes the
// sections whose parameters changed (memcmp per section), so a static patch costs ~nothing.
#pragma once
// AMP_HOT marks the per-sample / per-block audio path. Firmware builds define it as
// __attribute__((section(".time_critical.amp"))) so that code runs from SRAM instead of XIP flash
// (the whole chain runs per sample, its code does not fit the 16 KB XIP cache). Host builds: empty.
#ifndef AMP_HOT
#define AMP_HOT
#endif
#include <stdint.h>
#include <string.h>
#include "ampbox.hpp"
#include "fx.hpp"
#include "presets/pedal_voices.h"
#include "pedal_patch.hpp"

namespace pedal {

// ---------------------------------------------------------------- chain -----------------------------
template <int kDelayMax = 48000, int kRevArena = 42000, int kMaxFir = 256>
class Chain {
 public:
  static constexpr float kTargetLoudness = -18.f;    // NAM loudness every voice is trimmed to

  void init(float fs) {
    fs_ = fs;
    dcIn_.setHz(8.f, fs);
    lim_.set(-0.5f, 80.f, fs);
    dly_.clear();
    fadeLen_ = (int)(0.008f * fs);   // voice swap: 8 ms out + 8 ms in
    bypLen_ = (int)(0.010f * fs);
    firstA_ = firstB_ = true;
    swap_ = 0; fadeG_ = 1.f;
  }

  // control rate: once per audio block, before process().
  // The chain is split in two halves that can run on two cores (RP2350 firmware: core 1 runs A, core 0 runs B):
  //   A = DC block, gate key, wah, comp (pre), boost, amp voice, gate gain          (applyA / blockA)
  //   B = EQ, comp (post), modulation, delay, reverb, master, soft bypass, limiter  (applyB / blockB)
  // Each half only touches its own objects, so applyA/blockA and applyB/blockB may run concurrently on
  // different cores, each with its own copy of the same Patch.
  void apply(const Patch& p, const LiveCtl& lc) { applyA(p, lc); applyB(p, lc); }

  void applyA(const Patch& p, const LiveCtl& lc) {
    using namespace ampfx;
    const bool all = firstA_;
    const float expr = lc.expr;
    const bool ex = expr >= 0.f;
    const uint8_t tgt = p.out.exprTarget;

    // --- preamp voice / gains
    int v = p.pre.voice;
    if (v >= ampbox_presets::kNumVoices) v = ampbox_presets::kNumVoices - 1;
    if (all) { loadVoice(cur_, v, true); voice_ = v; }
    else if (v != voice_ && swap_ == 0) { loadVoice(cur_ ^ 1, v, false); voice_ = v; swap_ = 1; }   // IR prep: blockA
    float drive = p.pre.driveDb + ((ex && tgt == kExprDrive) ? (expr - 0.5f) * 24.f : 0.f);
    for (int k = 0; k < 2; ++k) {
      const ampbox_presets::Voice& vv = ampbox_presets::kVoices[slotVoice_[k]];
      eng_[k].setInputGain(dbToGain(vv.in_cal_db + lc.inputTrimDb + drive));
      eng_[k].setAntiAlias(p.pre.adaa ? ampbox::AA::ADAA1 : ampbox::AA::None);
      slotTrim_[k] = dbToGain(kTargetLoudness - vv.loudness + p.pre.levelDb);
    }
    if (all || memcmp(&p.gate, &lastA_.gate, sizeof(p.gate))) {
      gate_.on = p.gate.on; gate_.set(p.gate.thrDb, p.gate.relMs, p.gate.rangeDb, fs_);
    }
    if (all || memcmp(&p.comp, &lastA_.comp, sizeof(p.comp))) {
      compPre_.on = p.comp.on && !p.comp.post;
      compPre_.set((Compressor::Mode)p.comp.mode, p.comp.thrDb, p.comp.ratio, p.comp.attMs, p.comp.relMs, p.comp.makeupDb, p.comp.mix, fs_);
    }
    if (all || memcmp(&p.wah, &lastA_.wah, sizeof(p.wah))) {
      wah_.on = p.wah.on; wah_.set((Wah::Mode)p.wah.mode, p.wah.q, p.wah.sens, p.wah.rateHz, fs_);
    }
    wah_.pos = (ex && tgt == kExprWah) ? expr : p.wah.pos;
    if (all || memcmp(&p.boost, &lastA_.boost, sizeof(p.boost)))
      boost_.set((Boost::Mode)p.boost.mode, p.boost.gainDb, p.boost.toneHz, fs_);
    lastA_ = p;
    firstA_ = false;
  }

  void applyB(const Patch& p, const LiveCtl& lc) {
    using namespace ampfx;
    const bool all = firstB_;
    const float expr = lc.expr;
    const bool ex = expr >= 0.f;
    const uint8_t tgt = p.out.exprTarget;
    if (all || memcmp(&p.comp, &lastB_.comp, sizeof(p.comp))) {
      compPost_.on = p.comp.on && p.comp.post;
      compPost_.set((Compressor::Mode)p.comp.mode, p.comp.thrDb, p.comp.ratio, p.comp.attMs, p.comp.relMs, p.comp.makeupDb, p.comp.mix, fs_);
    }
    if (all || memcmp(&p.eq, &lastB_.eq, sizeof(p.eq))) {
      eq_.on = p.eq.on;
      for (int i = 0; i < 6; ++i) { eq_.band[i].on = p.eq.bandOn[i]; eq_.band[i].f = p.eq.f[i]; eq_.band[i].q = p.eq.q[i]; eq_.band[i].g = p.eq.g[i]; }
      eq_.design(fs_);
    }
    const float modDepth = (ex && tgt == kExprModDepth) ? expr : p.mod.depth;
    if (all || memcmp(&p.mod, &lastB_.mod, sizeof(p.mod)) || modDepth != lastModDepth_) {
      mod_.set((Modulation::Type)p.mod.type, p.mod.rateHz, modDepth, p.mod.mix, p.mod.fb, fs_);
      lastModDepth_ = modDepth;
    }
    float dms = p.dly.ms;
    static const float kDiv[6] = {1.f, 1.f, 0.75f, 0.5f, 2.f / 3.f, 0.25f};   // -, 1/4, dotted 1/8, 1/8, 1/4T, 1/16
    if (p.dly.sync && lc.tapMs > 0.f) dms = lc.tapMs * kDiv[p.dly.sync < 6 ? p.dly.sync : 1];
    const float dmix = (ex && tgt == kExprDelayMix) ? expr : p.dly.mix;
    if (all || memcmp(&p.dly, &lastB_.dly, sizeof(p.dly)) || dms != lastDms_ || dmix != lastDmix_) {
      dly_.on = p.dly.on;
      dly_.set((typename Dly::Mode)p.dly.mode, dms, p.dly.fb, dmix, p.dly.mod, p.dly.hiCutHz, p.dly.loCutHz, p.dly.duck, p.dly.ping, fs_);
      lastDms_ = dms; lastDmix_ = dmix;
    }
    const float rmix = (ex && tgt == kExprReverbMix) ? expr : p.rev.mix;
    if (all || memcmp(&p.rev, &lastB_.rev, sizeof(p.rev)) || rmix != lastRmix_) {
      rev_.configure((typename Rev::Type)p.rev.type, p.rev.size, fs_, all);   // later changes: rebuilt over blocks
      rev_.set(p.rev.decay, p.rev.damp, p.rev.preMs, rmix, p.rev.mod);
      lastRmix_ = rmix;
    }
    float vol = lc.master * dbToGain(p.out.levelDb);
    if (ex && tgt == kExprVolume) vol *= expr * expr;
    masterTgt_ = vol;
    bypassTgt_ = lc.bypass;
    lastB_ = p;
    firstB_ = false;
  }

  // inMono: guitar (float, full scale +-1); outL/outR: float. n must be a multiple of 16 (the amp
  // engine's cabinet convolution works on 16-sample blocks); a remainder is output as silence.
  AMP_HOT void process(const float* inMono, float* outL, float* outR, int n) {
    int o = 0;
    for (; o + kBlk <= n; o += kBlk) block(inMono + o, outL + o, outR + o);
    for (; o < n; ++o) outL[o] = outR[o] = 0.f;
  }

  // meters / UI feedback
  float compGrDb() const { return compPre_.on ? compPre_.lastGrDb : compPost_.lastGrDb; }
  float limGrDb() const { return lim_.lastGrDb; }
  bool gateOpen() const { return gate_.open; }
  int voice() const { return voice_; }
  bool fading() const { return swap_ != 0; }

 public:
  static constexpr int kBlk = 16;          // block size of process()/blockA()/blockB()

  // one 16-sample block through both halves (single-core use)
  AMP_HOT void block(const float* in, float* outL, float* outR) {
    float y[kBlk];
    blockA(in, y);
    blockB(y, in, outL, outR);
  }

  // first half: guitar in -> preamp out (mono, level-matched, gated)
  AMP_HOT void blockA(const float* in, float* y) {
    float x[kBlk], gg[kBlk];
    wah_.control(kBlk);
    for (int i = 0; i < kBlk; ++i) {
      float v = dcIn_.hp(in[i]);
      gg[i] = gate_.key(v);
      v = wah_.tick(v);
      v = compPre_.tick(v);
      x[i] = boost_.tick(v);
    }
    // ONE engine runs. A voice change dips the output (fade out, swap, fade in) instead of running two
    // engines in parallel, which would not fit the M33 cycle budget. Delay / reverb tails carry on.
    if (swap_ == 1 && !eng_[cur_ ^ 1].ready()) eng_[cur_ ^ 1].prepareStep();   // 1 IR partition per block
    eng_[cur_].processBlock16(x, y);
    const float trim = slotTrim_[cur_];
    const float st = 1.f / (float)fadeLen_;
    for (int i = 0; i < kBlk; ++i) {
      if (swap_ == 1) fadeG_ = fadeG_ > st ? fadeG_ - st : 0.f;
      else if (swap_ == 2) fadeG_ = fadeG_ < 1.f - st ? fadeG_ + st : 1.f;
      y[i] *= trim * fadeG_ * gg[i];
    }
    if (swap_ == 1 && fadeG_ <= 0.f && eng_[cur_ ^ 1].ready()) { cur_ ^= 1; swap_ = 2; }
    else if (swap_ == 2 && fadeG_ >= 1.f) swap_ = 0;
  }

  // second half: preamp out (+ the dry input for the soft bypass) -> stereo out
  AMP_HOT void blockB(const float* y, const float* dry, float* outL, float* outR) {
    mod_.control();
    rev_.service();
    const float mStep = (masterTgt_ - master_) / (float)kBlk;   // per-block linear ramp, no zipper
    const float bStep = 1.f / (float)bypLen_;
    for (int i = 0; i < kBlk; ++i) {
      float v = eq_.tick(y[i]);
      v = compPost_.tick(v);
      float L, R;
      mod_.tick(v, L, R);
      dly_.tick(L, R, L, R);
      rev_.tick(L, R, L, R);
      master_ += mStep;
      L *= master_; R *= master_;
      // click-free soft bypass
      if (bypassTgt_) bypGain_ = bypGain_ < 1.f - bStep ? bypGain_ + bStep : 1.f;
      else bypGain_ = bypGain_ > bStep ? bypGain_ - bStep : 0.f;
      if (bypGain_ > 0.f) { L += bypGain_ * (dry[i] - L); R += bypGain_ * (dry[i] - R); }
      lim_.tick(L, R);
      outL[i] = L; outR[i] = R;
    }
    master_ = masterTgt_;
  }

 private:
  using Dly = ampfx::StereoDelay<kDelayMax>;
  using Rev = ampfx::Reverb<kRevArena>;
  struct PresetRam { ampbox::Preset p; float fir[kMaxFir > 0 ? kMaxFir : 1]; };

  // copy the voice's coefficients from flash into RAM (no XIP-cache misses in the audio loop)
  // now = false: only the cheap part; blockA finishes the cab-IR transform one partition per block
  void loadVoice(int slot, int v, bool now) {
    const ampbox::Preset* src = ampbox_presets::kVoices[v].preset;
    PresetRam& r = ram_[slot];
    memcpy(&r.p, src, sizeof(ampbox::Preset));
    const int nf = src->n_fir <= kMaxFir ? src->n_fir : 0;
    for (int i = 0; i < nf; ++i) r.fir[i] = src->fir[i];
    r.p.n_fir = (uint16_t)nf;
    r.p.fir = nf ? r.fir : nullptr;
    if (now) eng_[slot].setPreset(&r.p); else eng_[slot].setPresetDeferred(&r.p);
    slotVoice_[slot] = v;
  }

  float fs_ = 48000.f;
  Patch lastA_, lastB_;
  bool firstA_ = true, firstB_ = true;
  // preamp
  ampbox::Engine<kMaxFir> eng_[2];
  PresetRam ram_[2];
  int slotVoice_[2] = {0, 0};
  float slotTrim_[2] = {1.f, 1.f};
  int cur_ = 0, voice_ = 0, swap_ = 0, fadeLen_ = 384;   // swap_: 0 idle, 1 fading out, 2 fading in
  float fadeG_ = 1.f;
  // fx
  ampfx::OnePole dcIn_;
  ampfx::NoiseGate gate_;
  ampfx::Compressor compPre_, compPost_;
  ampfx::Wah wah_;
  ampfx::Boost boost_;
  ampfx::StudioEq eq_;
  ampfx::Modulation mod_;
  Dly dly_;
  Rev rev_;
  ampfx::Limiter lim_;
  float master_ = 0.f, masterTgt_ = 1.f, lastModDepth_ = -1.f, lastDms_ = -1.f, lastDmix_ = -1.f, lastRmix_ = -1.f;
  bool bypassTgt_ = false;
  float bypGain_ = 0.f;
  int bypLen_ = 480;
};

}  // namespace pedal
