// pedal_patch.hpp - the stored scene (Patch) and live controls of the preamp pedal.
// Plain data only (no DSP, no presets) so UI / storage code can include it without pulling in the
// amp models. Every struct has explicit padding bytes (_r) so memcmp/CRC over a Patch is well defined.
#pragma once
#include <stdint.h>

namespace pedal {

// ---------------------------------------------------------------- patch (one scene) ----------------
struct PreampP { uint8_t voice = 1, adaa = 1, _r[2] = {0, 0}; float driveDb = 0.f, levelDb = 0.f; };
struct GateP   { uint8_t on = 1, _r[3] = {0, 0, 0}; float thrDb = -62.f, relMs = 90.f, rangeDb = 70.f; };
struct CompP   { uint8_t on = 0, mode = 0, post = 0, _r = 0; float thrDb = -24.f, ratio = 4.f, attMs = 8.f, relMs = 120.f, makeupDb = 6.f, mix = 1.f; };
struct WahP    { uint8_t on = 0, mode = 0, _r[2] = {0, 0}; float q = 5.f, pos = 0.5f, sens = 0.5f, rateHz = 1.f; };
struct BoostP  { uint8_t mode = 0, _r[3] = {0, 0, 0}; float gainDb = 6.f, toneHz = 7000.f; };
struct EqP     { uint8_t on = 0, bandOn[6] = {1, 0, 0, 0, 0, 0}, _r = 0;
                 float f[6] = {70.f, 120.f, 500.f, 2000.f, 4500.f, 9000.f};
                 float q[6] = {0.7f, 0.7f, 0.9f, 1.2f, 0.7f, 0.7f};
                 float g[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; };
struct ModP    { uint8_t type = 0, _r[3] = {0, 0, 0}; float rateHz = 0.8f, depth = 0.5f, mix = 0.5f, fb = 0.3f; };
struct DelayP  { uint8_t on = 0, mode = 1, ping = 1, sync = 0; float ms = 380.f, fb = 0.35f, mix = 0.28f, mod = 0.25f,
                 hiCutHz = 6000.f, loCutHz = 120.f, duck = 0.3f; };
struct ReverbP { uint8_t type = 1, _r[3] = {0, 0, 0}; float size = 0.85f, decay = 0.5f, damp = 0.35f, preMs = 20.f,
                 mix = 0.18f, mod = 0.5f; };
struct OutP    { float levelDb = 0.f; uint8_t exprTarget = 1, _r[3] = {0, 0, 0}; };

struct Patch {
  uint32_t magic = 0x50414D50u;   // 'PAMP'
  uint16_t version = 1, _r = 0;
  char name[12] = "SCENE";
  PreampP pre; GateP gate; CompP comp; WahP wah; BoostP boost; EqP eq; ModP mod; DelayP dly; ReverbP rev; OutP out;
};

enum ExprTarget : uint8_t { kExprNone = 0, kExprVolume = 1, kExprWah = 2, kExprDrive = 3, kExprDelayMix = 4,
                            kExprReverbMix = 5, kExprModDepth = 6 };

struct LiveCtl {               // values that are not stored in a scene
  float expr = -1.f;           // 0..1, < 0 = no pedal plugged in
  float tapMs = 0.f;           // last tapped quarter note (0 = none)
  float master = 1.f;          // master volume pot, linear 0..1 (audio taper applied by the UI)
  float inputTrimDb = 0.f;     // global INPUT CAL trim
  bool bypass = false;         // soft (DSP) bypass: dry signal, click-free
};

}  // namespace pedal
