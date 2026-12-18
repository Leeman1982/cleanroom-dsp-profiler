// board.h - pin maps. One profile is selected by platformio.ini (-DBOARD_...).
//
// BOARD_PEDAL_DSP_GTR: the Pedal_DSP_Gtr_Pico2 PCB (Raspberry Pi Pico 2 module, PCM1808 ADC, PCM5102A DAC,
// SSD1306 OLED, 4 encoders, 4 footswitches, master pot, expression jack, 1 NeoPixel). Pin numbers taken
// from that project's platformio.ini; nothing else from that project is used here.
//
// Pico 2 MODULE caveat: GPIO23/24/25/29 are not on the module's edge pins. On the module GPIO23 drives the
// SMPS power-save pin, GPIO24 senses VBUS, GPIO25 is the LED and GPIO29 reads VSYS/3. A mute relay or
// bypass switch wired to "GP23/GP24" therefore cannot work on a Pico 2 module; both are disabled (-1)
// here and the firmware uses a click-free soft (DSP) bypass instead. GPIO23 is driven HIGH on purpose:
// that puts the module's SMPS in PWM mode (lower ripple = lower audio noise floor).
#pragma once
#include <stdint.h>

namespace board {

#if defined(BOARD_CUSTOM)
// ---- edit for your board (placeholder layout: one encoder, no footswitches) ------------------------
constexpr int kI2sBclk = 2, kI2sLrck = 3;        // LRCK must be BCLK + 1 (arduino-pico PIO I2S)
constexpr int kI2sDout = 4, kI2sDin = 5;
constexpr int kI2sMclk = 21;                      // GPIO13/15/21/23/24/25: clock GPOUT; any other pin: PIO
constexpr int kOledSda = 8, kOledScl = 9;         // must be a valid I2C0 SDA/SCL pair
constexpr uint8_t kOledAddr = 0x3C;
constexpr int kNumEnc = 1;
constexpr int kEncA[4] = {10, -1, -1, -1}, kEncB[4] = {11, -1, -1, -1}, kEncSw[4] = {12, -1, -1, -1};
constexpr int kNumFs = 0;
constexpr int kFs[4] = {-1, -1, -1, -1};
constexpr int kPotMaster = -1, kPotExpr = -1;    // ADC pins 26..29, -1 = not fitted
constexpr int kNeoPixel = -1;
constexpr int kSmpsPs = -1;                       // 23 on a Pico 2 module
constexpr int kInputChannel = 0;                  // 0 = left, 1 = right, 2 = (L+R)/2
constexpr int kPcmFmt = -1;                       // PCM1808 FMT pin if wired to a GPIO (driven LOW = I2S)
#else
// ---- BOARD_PEDAL_DSP_GTR (default) ----------------------------------------------------------------
constexpr int kI2sBclk = 14, kI2sLrck = 15;
constexpr int kI2sDout = 16, kI2sDin = 17;
constexpr int kI2sMclk = 21;                      // CLOCK GPOUT0
constexpr int kOledSda = 0, kOledScl = 1;
constexpr uint8_t kOledAddr = 0x3C;
constexpr int kNumEnc = 4;                        // ENC1, ENC2, ENC3, ENC_PARA
constexpr int kEncA[4] = {2, 5, 8, 18}, kEncB[4] = {3, 6, 9, 19}, kEncSw[4] = {4, 7, 10, 20};
constexpr int kNumFs = 4;
constexpr int kFs[4] = {11, 12, 13, 22};
constexpr int kPotMaster = 26, kPotExpr = 27;
constexpr int kNeoPixel = 28;
constexpr int kSmpsPs = 23;
constexpr int kInputChannel = 0;
constexpr int kPcmFmt = -1;                       // hard-wired on the PCB
#endif

static_assert(kI2sLrck == kI2sBclk + 1, "arduino-pico I2S: LRCK must be BCLK + 1");
static_assert(kNumEnc >= 1 && kNumEnc <= 4, "1..4 encoders");

}  // namespace board
