// clocks.h - system clock, flash timing and codec master clock.
//
// 307.2 MHz is the one clock near 300 MHz that gives EXACT 48 kHz audio with integer dividers only:
//   12 MHz XOSC x 128 = 1536 MHz VCO, / 5 / 1  = 307.2 MHz
//   MCLK  = 307.2 MHz / 25            = 12.288 MHz = 256 x 48 kHz  (clock GPOUT, integer divider)
//   I2S   = 307.2 MHz / (48k x 64 x 4) = 25.0 PIO divider (duplex PIO program: 4 cycles per bit)
// Fallback (AUDIO_CLOCK_307M=0): stock 150 MHz, MCLK = 150/12 = 12.5 MHz, fs = 48828.125 Hz (integer
// dividers again; the amp models then run 1.7 % sharp in frequency, i.e. their EQ shifts by 0.03 octave).
#pragma once
#include <stdint.h>

namespace clk {

bool begin();                 // core 0, first thing in setup(): VREG, flash divider, sys clock, MCLK
float sampleRate();           // 48000.0 or 48828.125
int sampleRateInt();          // value passed to I2S::setFrequency (gives an integer PIO divider)
uint32_t sysHz();
bool overclocked();
uint32_t flashTiming();       // QMI M0 TIMING to restore after a flash erase/program (see storage.cpp)

}  // namespace clk
