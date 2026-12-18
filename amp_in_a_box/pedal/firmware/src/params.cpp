#include "params.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "shared.h"

using pedal::Patch;
#define OFF(m) ((uint16_t)offsetof(Patch, m))

namespace {
const char* const kOnOff[] = {"Off", "On"};
const char* const kCompMode[] = {"Studio", "Opto", "Fast"};
const char* const kPrePost[] = {"Pre amp", "Post amp"};
const char* const kWahMode[] = {"Pedal", "Auto", "LFO"};
const char* const kBoostMode[] = {"Off", "Clean", "Tight", "Drive"};
const char* const kModType[] = {"Off", "Chorus", "Flanger", "Vibrato", "Phaser", "Tremolo"};
const char* const kDlyMode[] = {"Digital", "Tape", "Analog"};
const char* const kSync[] = {"ms", "1/4", "1/8.", "1/8", "1/4T", "1/16"};
const char* const kRevType[] = {"Off", "Plate", "Hall", "Room"};
const char* const kExpr[] = {"None", "Volume", "Wah", "Drive", "Dly mix", "Rev mix", "Mod dep"};

const Param kAmp[] = {
  {"Voice", OFF(pre.voice), kVoice, 0, 255, 1, nullptr, ""},
  {"Drive", OFF(pre.driveDb), kF32, -12, 24, 0.5f, nullptr, "dB"},
  {"Level", OFF(pre.levelDb), kF32, -24, 12, 0.5f, nullptr, "dB"},
  {"AntiAlias", OFF(pre.adaa), kList, 0, 1, 1, kOnOff, ""},
};
const Param kGate[] = {
  {"Gate", OFF(gate.on), kList, 0, 1, 1, kOnOff, ""},
  {"Thresh", OFF(gate.thrDb), kF32, -90, -30, 1, nullptr, "dB"},
  {"Release", OFF(gate.relMs), kF32, 20, 500, 5, nullptr, "ms"},
  {"Range", OFF(gate.rangeDb), kF32, 10, 90, 1, nullptr, "dB"},
};
const Param kComp[] = {
  {"Comp", OFF(comp.on), kList, 0, 1, 1, kOnOff, ""},
  {"Mode", OFF(comp.mode), kList, 0, 2, 1, kCompMode, ""},
  {"Position", OFF(comp.post), kList, 0, 1, 1, kPrePost, ""},
  {"Thresh", OFF(comp.thrDb), kF32, -50, 0, 1, nullptr, "dB"},
  {"Ratio", OFF(comp.ratio), kF32, 1, 20, 0.5f, nullptr, ":1"},
  {"Attack", OFF(comp.attMs), kF32, 0.1f, 100, 0.5f, nullptr, "ms"},
  {"Release", OFF(comp.relMs), kF32, 10, 1000, 10, nullptr, "ms"},
  {"Makeup", OFF(comp.makeupDb), kF32, 0, 24, 0.5f, nullptr, "dB"},
  {"Mix", OFF(comp.mix), kF32, 0, 1, 0.02f, nullptr, ""},
};
const Param kWah[] = {
  {"Wah", OFF(wah.on), kList, 0, 1, 1, kOnOff, ""},
  {"Mode", OFF(wah.mode), kList, 0, 2, 1, kWahMode, ""},
  {"Q", OFF(wah.q), kF32, 1, 12, 0.25f, nullptr, ""},
  {"Position", OFF(wah.pos), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Sens", OFF(wah.sens), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Rate", OFF(wah.rateHz), kF32, 0.1f, 8, 0.05f, nullptr, "Hz"},
};
const Param kBoost[] = {
  {"Boost", OFF(boost.mode), kList, 0, 3, 1, kBoostMode, ""},
  {"Gain", OFF(boost.gainDb), kF32, 0, 24, 0.5f, nullptr, "dB"},
  {"Tone", OFF(boost.toneHz), kF32, 1000, 12000, 100, nullptr, "Hz"},
};
const Param kEq[] = {
  {"EQ", OFF(eq.on), kList, 0, 1, 1, kOnOff, ""},
  {"HPF", OFF(eq.bandOn[0]), kList, 0, 1, 1, kOnOff, ""},
  {"HPF f", OFF(eq.f[0]), kF32, 20, 300, 5, nullptr, "Hz"},
  {"Low", OFF(eq.bandOn[1]), kList, 0, 1, 1, kOnOff, ""},
  {"Low f", OFF(eq.f[1]), kF32, 60, 400, 5, nullptr, "Hz"},
  {"Low g", OFF(eq.g[1]), kF32, -12, 12, 0.5f, nullptr, "dB"},
  {"Mid1", OFF(eq.bandOn[2]), kList, 0, 1, 1, kOnOff, ""},
  {"Mid1 f", OFF(eq.f[2]), kF32, 150, 1500, 10, nullptr, "Hz"},
  {"Mid1 Q", OFF(eq.q[2]), kF32, 0.3f, 4, 0.1f, nullptr, ""},
  {"Mid1 g", OFF(eq.g[2]), kF32, -12, 12, 0.5f, nullptr, "dB"},
  {"Mid2", OFF(eq.bandOn[3]), kList, 0, 1, 1, kOnOff, ""},
  {"Mid2 f", OFF(eq.f[3]), kF32, 800, 6000, 50, nullptr, "Hz"},
  {"Mid2 Q", OFF(eq.q[3]), kF32, 0.3f, 4, 0.1f, nullptr, ""},
  {"Mid2 g", OFF(eq.g[3]), kF32, -12, 12, 0.5f, nullptr, "dB"},
  {"High", OFF(eq.bandOn[4]), kList, 0, 1, 1, kOnOff, ""},
  {"High f", OFF(eq.f[4]), kF32, 2000, 10000, 100, nullptr, "Hz"},
  {"High g", OFF(eq.g[4]), kF32, -12, 12, 0.5f, nullptr, "dB"},
  {"LPF", OFF(eq.bandOn[5]), kList, 0, 1, 1, kOnOff, ""},
  {"LPF f", OFF(eq.f[5]), kF32, 3000, 16000, 100, nullptr, "Hz"},
};
const Param kMod[] = {
  {"Type", OFF(mod.type), kList, 0, 5, 1, kModType, ""},
  {"Rate", OFF(mod.rateHz), kF32, 0.05f, 10, 0.05f, nullptr, "Hz"},
  {"Depth", OFF(mod.depth), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Mix", OFF(mod.mix), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Feedback", OFF(mod.fb), kF32, -0.95f, 0.95f, 0.05f, nullptr, ""},
};
const Param kDly[] = {
  {"Delay", OFF(dly.on), kList, 0, 1, 1, kOnOff, ""},
  {"Mode", OFF(dly.mode), kList, 0, 2, 1, kDlyMode, ""},
  {"PingPong", OFF(dly.ping), kList, 0, 1, 1, kOnOff, ""},
  {"Sync", OFF(dly.sync), kList, 0, 5, 1, kSync, ""},
  {"Time", OFF(dly.ms), kF32, 20, 980, 5, nullptr, "ms"},
  {"Feedback", OFF(dly.fb), kF32, 0, 0.95f, 0.01f, nullptr, ""},
  {"Mix", OFF(dly.mix), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Mod", OFF(dly.mod), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Hi cut", OFF(dly.hiCutHz), kF32, 1000, 12000, 100, nullptr, "Hz"},
  {"Lo cut", OFF(dly.loCutHz), kF32, 20, 600, 5, nullptr, "Hz"},
  {"Duck", OFF(dly.duck), kF32, 0, 1, 0.02f, nullptr, ""},
};
const Param kRev[] = {
  {"Type", OFF(rev.type), kList, 0, 3, 1, kRevType, ""},
  {"Size", OFF(rev.size), kF32, 0.3f, 1.5f, 0.05f, nullptr, ""},
  {"Decay", OFF(rev.decay), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Damping", OFF(rev.damp), kF32, 0, 1, 0.02f, nullptr, ""},
  {"PreDelay", OFF(rev.preMs), kF32, 0, 250, 2, nullptr, "ms"},
  {"Mix", OFF(rev.mix), kF32, 0, 1, 0.02f, nullptr, ""},
  {"Mod", OFF(rev.mod), kF32, 0, 1, 0.02f, nullptr, ""},
};
const Param kOut[] = {
  {"Level", OFF(out.levelDb), kF32, -24, 12, 0.5f, nullptr, "dB"},
  {"Expr", OFF(out.exprTarget), kList, 0, 6, 1, kExpr, ""},
};
#define N(a) (uint8_t)(sizeof(a) / sizeof(a[0]))
}  // namespace

const Page kPages[] = {
  {"AMP", kAmp, N(kAmp), -1},
  {"GATE", kGate, N(kGate), (int16_t)OFF(gate.on)},
  {"COMP", kComp, N(kComp), (int16_t)OFF(comp.on)},
  {"WAH", kWah, N(kWah), (int16_t)OFF(wah.on)},
  {"BOOST", kBoost, N(kBoost), -1},
  {"EQ", kEq, N(kEq), (int16_t)OFF(eq.on)},
  {"MOD", kMod, N(kMod), -1},
  {"DELAY", kDly, N(kDly), (int16_t)OFF(dly.on)},
  {"REVERB", kRev, N(kRev), -1},
  {"OUTPUT", kOut, N(kOut), -1},
};
const int kNumPages = sizeof(kPages) / sizeof(kPages[0]);

float paramGet(const Patch& p, const Param& d) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&p) + d.off;
  if (d.type == kF32) { float f; memcpy(&f, b, 4); return f; }
  return (float)*b;
}

void paramSet(Patch& p, const Param& d, float v) {
  float mx = d.mx;
  if (d.type == kVoice) mx = (float)(audioNumVoices() - 1);
  v = v < d.mn ? d.mn : (v > mx ? mx : v);
  uint8_t* b = reinterpret_cast<uint8_t*>(&p) + d.off;
  if (d.type == kF32) memcpy(b, &v, 4);
  else *b = (uint8_t)lrintf(v);
}

void paramStep(Patch& p, const Param& d, int detents, bool fine) {
  const float st = (d.type == kF32 && fine) ? d.step * 0.1f : d.step;
  float v = paramGet(p, d) + st * (float)detents;
  if (d.type == kF32) v = st * roundf(v / st);   // stay on the grid
  paramSet(p, d, v);
}

void paramFormat(const Patch& p, const Param& d, char* buf, int n) {
  const float v = paramGet(p, d);
  switch (d.type) {
    case kVoice: snprintf(buf, n, "%s", audioVoiceName((int)v)); break;
    case kList: snprintf(buf, n, "%s", d.labels[(int)v]); break;
    case kU8: snprintf(buf, n, "%d%s", (int)v, d.unit); break;
    case kF32:
      if (fabsf(v) >= 1000.f) snprintf(buf, n, "%.1fk%s", v / 1000.f, d.unit);
      else if (d.step >= 1.f) snprintf(buf, n, "%.0f%s", v, d.unit);
      else if (d.step >= 0.1f) snprintf(buf, n, "%.1f%s", v, d.unit);
      else snprintf(buf, n, "%.2f%s", v, d.unit);
      break;
  }
}

bool pageEnabled(const Patch& p, const Page& pg) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&p);
  if (pg.enableOff >= 0) return b[pg.enableOff] != 0;
  if (pg.params == kBoost) return p.boost.mode != 0;
  if (pg.params == kMod) return p.mod.type != 0;
  if (pg.params == kRev) return p.rev.type != 0;
  return true;
}

void pageToggle(Patch& p, const Page& pg) {
  uint8_t* b = reinterpret_cast<uint8_t*>(&p);
  if (pg.enableOff >= 0) { b[pg.enableOff] = !b[pg.enableOff]; return; }
  // type-selected sections: toggle between Off and the first real type
  if (pg.params == kBoost) p.boost.mode = p.boost.mode ? 0 : 2;
  else if (pg.params == kMod) p.mod.type = p.mod.type ? 0 : 1;
  else if (pg.params == kRev) p.rev.type = p.rev.type ? 0 : 1;
}
