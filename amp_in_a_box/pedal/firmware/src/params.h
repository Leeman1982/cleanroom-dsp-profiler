// params.h - every editable scene parameter, as a table the UI walks (no per-parameter UI code).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "pedal_patch.hpp"

enum PType : uint8_t { kF32, kU8, kList, kVoice };

struct Param {
  const char* name;            // <= 9 chars (OLED: 21 columns)
  uint16_t off;                // byte offset inside pedal::Patch
  PType type;
  float mn, mx, step;          // step = one encoder detent (x0.1 with "fine")
  const char* const* labels;   // kList
  const char* unit;
};

struct Page {
  const char* title;
  const Param* params;
  uint8_t n;
  int16_t enableOff;           // offset of the section's on/off byte, -1 = none (toggled by a button)
};

extern const Page kPages[];
extern const int kNumPages;

float paramGet(const pedal::Patch& p, const Param& d);
void paramSet(pedal::Patch& p, const Param& d, float v);
void paramStep(pedal::Patch& p, const Param& d, int detents, bool fine);
void paramFormat(const pedal::Patch& p, const Param& d, char* buf, int n);   // value + unit
bool pageEnabled(const pedal::Patch& p, const Page& pg);
void pageToggle(pedal::Patch& p, const Page& pg);
