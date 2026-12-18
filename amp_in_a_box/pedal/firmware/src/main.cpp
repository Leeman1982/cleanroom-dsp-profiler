// main.cpp - preamp pedal firmware entry points (earlephilhower arduino-pico core, RP2350).
//   core 0: UI (ui.cpp) + audio half B in a doorbell interrupt     core 1: I2S + audio half A (audio.cpp)
#include <Arduino.h>
#include "board.h"
#include "clocks.h"
#include "shared.h"
#include "ui.h"

bool core1_separate_stack = true;   // 8 KB stack for core 1 instead of the 4 KB scratch bank

namespace {
volatile bool s_startAudio = false;
bool s_clkOk = false;
}

// Runs from main() BEFORE USB and before core 1 is launched: the only safe place to change VREG, the
// flash clock divider and the system clock (nothing else may be fetching from flash at that moment).
void initVariant() {
  if (board::kSmpsPs >= 0) { pinMode(board::kSmpsPs, OUTPUT); digitalWrite(board::kSmpsPs, HIGH); }
  if (board::kPcmFmt >= 0) { pinMode(board::kPcmFmt, OUTPUT); digitalWrite(board::kPcmFmt, LOW); }
  s_clkOk = clk::begin();
}

void setup() {
  uiBegin();
  const bool bellOk = audioCore0Begin();
  if (!bellOk) Serial.println("no free SIO doorbell: audio not started");
  s_startAudio = s_clkOk && bellOk;
}

void loop() {
  uiLoop();
}

void setup1() {
  while (!s_startAudio) delay(1);
  audioBegin();
}

void loop1() {
  if (g_audioUp) audioLoop();
  else delay(10);
}
