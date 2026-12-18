#include "clocks.h"
#include <Arduino.h>
#include <hardware/clocks.h>
#include <hardware/vreg.h>
#include <hardware/pio.h>
#include <hardware/sync.h>
#include <hardware/structs/qmi.h>
#include "board.h"

#ifndef AUDIO_CLOCK_307M
#define AUDIO_CLOCK_307M 1
#endif

namespace clk {
namespace {

uint32_t g_sysHz = 150000000u;
uint32_t g_qmiTiming = 0;
bool g_oc = false;

#if AUDIO_CLOCK_307M
// Must run from RAM: we change the timing of the very flash we would otherwise be executing from.
void __no_inline_not_in_flash_func(setQmiTiming)(uint32_t t) {
  const uint32_t s = save_and_disable_interrupts();
  qmi_hw->m[0].timing = t;
  __asm volatile("dsb\n\tisb" ::: "memory");
  restore_interrupts(s);
}
#endif

bool isGpoutPin(int pin) {
  return pin == 21 || pin == 23 || pin == 24 || pin == 25 || pin == 13 || pin == 15;   // RP2350
}

// MCLK on a non-GPOUT pin: 2-instruction PIO square wave, period = sys/mclk cycles (hand-assembled
// SET PINS with delay, so no pioasm step is needed).
bool startPioMclk(int pin, uint32_t period) {
  if (period < 4 || period > 64) return false;
  static uint16_t prog[2];
  const uint32_t hi = period / 2, lo = period - hi;
  prog[0] = (uint16_t)(0xE000u | ((hi - 1u) << 8) | 1u);   // set pins, 1 [hi-1]
  prog[1] = (uint16_t)(0xE000u | ((lo - 1u) << 8) | 0u);   // set pins, 0 [lo-1]
  pio_program_t p = {};
  p.instructions = prog;
  p.length = 2;
  p.origin = -1;
  PIO pio;
  uint sm, off;
  if (!pio_claim_free_sm_and_add_program_for_gpio_range(&p, &pio, &sm, &off, (uint)pin, 1, true)) return false;
  pio_sm_config c = pio_get_default_sm_config();
  sm_config_set_set_pins(&c, (uint)pin, 1);
  sm_config_set_wrap(&c, off, off + 1);
  sm_config_set_clkdiv(&c, 1.0f);
  pio_gpio_init(pio, (uint)pin);
  pio_sm_set_consecutive_pindirs(pio, sm, (uint)pin, 1, true);
  pio_sm_init(pio, sm, off, &c);
  pio_sm_set_enabled(pio, sm, true);
  return true;
}

}  // namespace

bool begin() {
#if AUDIO_CLOCK_307M
  // 1) core voltage up first (1.10 V default). 1.20 V is a guess with margin, not a characterised value.
  vreg_set_voltage(VREG_VOLTAGE_1_20);
  busy_wait_us(1000);
  // 2) flash clock: keep SCK and the read-sample delay at what the SDK uses at 150 MHz (75 MHz, ~6.5 ns):
  //    CLKDIV 4 -> 76.8 MHz, RXDELAY 4 half-cycles = 6.5 ns at 307.2 MHz. Never faster than the boot setup.
  uint32_t t = qmi_hw->m[0].timing;
  const uint32_t fdiv = (t & QMI_M0_TIMING_CLKDIV_BITS) >> QMI_M0_TIMING_CLKDIV_LSB;
  if (fdiv < 4) {
    t = (t & ~QMI_M0_TIMING_CLKDIV_BITS) | (4u << QMI_M0_TIMING_CLKDIV_LSB);
    t = (t & ~QMI_M0_TIMING_RXDELAY_BITS) | (4u << QMI_M0_TIMING_RXDELAY_LSB);
    setQmiTiming(t);
  }
  g_qmiTiming = qmi_hw->m[0].timing;
  // 3) PLL: 12 MHz x 128 / 5 / 1
  g_oc = set_sys_clock_khz(307200, false);
#endif
  g_qmiTiming = qmi_hw->m[0].timing;
  g_sysHz = clock_get_hz(clk_sys);

  // codec master clock = 256 fs
  const uint32_t div = g_oc ? 25u : 12u;
  if (g_sysHz % div) return false;
  if (isGpoutPin(board::kI2sMclk)) {
    clock_gpio_init(board::kI2sMclk, CLOCKS_CLK_GPOUT0_CTRL_AUXSRC_VALUE_CLK_SYS, (float)div);
  } else if (!startPioMclk(board::kI2sMclk, div)) {
    return false;
  }
  return true;
}

float sampleRate() { return (float)((double)g_sysHz / ((g_oc ? 25.0 : 12.0) * 256.0)); }
int sampleRateInt() { return g_oc ? 48000 : 48828; }
uint32_t sysHz() { return g_sysHz; }
bool overclocked() { return g_oc; }
uint32_t flashTiming() { return g_qmiTiming; }

}  // namespace clk
