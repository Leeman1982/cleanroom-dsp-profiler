// shared.h - the only state shared between core 0 (UI + audio half B in an interrupt) and core 1 (audio).
//
//  core 0 -> core 1: the current scene (Patch) + live controls, published with a sequence lock.
//                    Core 1 copies it at a block boundary, so it never sees a half-written patch.
//  core 1 -> core 0: meters (single 32-bit words, naturally atomic).
#pragma once
#include <stdint.h>
#include "pedal_patch.hpp"

struct Meters {
  volatile float inPeak = 0.f, outPeak = 0.f;   // linear, max since last read by the UI
  volatile float compGrDb = 0.f, limGrDb = 0.f;
  volatile float load = 0.f, loadPeak = 0.f;   // pipeline time / block period (0..1+), averaged over ~85 ms
  volatile float loadA = 0.f, loadB = 0.f;     // half A (core 1) and half B (core 0) alone
  volatile uint32_t blocks = 0, overruns = 0;  // overrun = one block took longer than its period
  volatile uint8_t gateOpen = 0, fading = 0, inClip = 0, voice = 0;
};

extern Meters g_meters;
extern volatile uint8_t g_muteReq;     // core 0 asks core 1 to fade the output to silence
extern volatile uint8_t g_muted;       // core 1: output is silent (safe to idle the core / write flash)
extern volatile uint8_t g_audioUp;     // core 1: I2S running

void publishPatch(const pedal::Patch& p, const pedal::LiveCtl& lc);           // core 0
bool fetchPatch(pedal::Patch& p, pedal::LiveCtl& lc, uint32_t& seen);         // core 1, once per block

// audio.cpp
bool audioCore0Begin();     // core 0, in setup(): claims the doorbell for half B, before audio starts
bool audioBegin();          // core 1
void audioLoop();
int audioNumVoices();
const char* audioVoiceName(int v);
bool audioVoiceExperimental(int v);
