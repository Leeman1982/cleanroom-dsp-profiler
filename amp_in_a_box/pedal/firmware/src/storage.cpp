#include "storage.h"
#include <Arduino.h>
#include <string.h>
#include <hardware/flash.h>
#include <hardware/sync.h>
#include <hardware/structs/qmi.h>
#include "clocks.h"
#include "shared.h"

extern "C" uint8_t _EEPROM_start[];   // 4 KB sector reserved by the arduino-pico linker script

namespace {

uint8_t s_sector[FLASH_SECTOR_SIZE] __attribute__((aligned(4)));

uint32_t crc32(const uint8_t* p, size_t n) {
  uint32_t c = 0xFFFFFFFFu;
  while (n--) {
    c ^= *p++;
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}

uint32_t storeCrc(const Store& s) { return crc32(reinterpret_cast<const uint8_t*>(&s), offsetof(Store, crc)); }

// Runs from RAM with interrupts off; core 1 is parked (rp2040.idleOtherCore) by the caller.
// The SDK re-runs the boot-time XIP setup after erase/program, which resets the flash clock divider to
// its boot value; restore ours before any code is fetched from flash at 307.2 MHz again.
void __no_inline_not_in_flash_func(writeSector)(uint32_t off, const uint8_t* data, uint32_t qmiTiming) {
  const uint32_t ints = save_and_disable_interrupts();
  flash_range_erase(off, FLASH_SECTOR_SIZE);
  qmi_hw->m[0].timing = qmiTiming;
  flash_range_program(off, data, FLASH_SECTOR_SIZE);
  qmi_hw->m[0].timing = qmiTiming;
  __asm volatile("dsb\n\tisb" ::: "memory");
  restore_interrupts(ints);
}

void name(pedal::Patch& p, const char* n) { strncpy(p.name, n, sizeof(p.name) - 1); p.name[sizeof(p.name) - 1] = 0; }

}  // namespace

void storeFactory(Store& s) {
  // (no Store temporaries: 3.5 KB would not be welcome on a core stack)
  s.magic = kStoreMagic; s.version = 1; s.g = Globals();
  using pedal::Patch;
  for (int i = 0; i < kScenes; ++i) s.scenes[i] = Patch();
  Patch* P = s.scenes;
  // voice numbers: see amp_in_a_box/mcu/presets/pedal_voices.h
  // bank 1 - Friedman
  name(P[0], "FR CLEAN");  P[0].pre.voice = 0;  P[0].gate.on = 0; P[0].comp.on = 1; P[0].comp.mode = 1;
  P[0].mod.type = 1; P[0].mod.mix = 0.35f; P[0].rev.type = 1; P[0].rev.mix = 0.22f;
  name(P[1], "FR CRUNCH"); P[1].pre.voice = 1;  P[1].dly.on = 1; P[1].dly.mode = 1; P[1].dly.ms = 360.f; P[1].dly.mix = 0.18f;
  P[1].rev.mix = 0.14f;
  name(P[2], "FR LEAD");   P[2].pre.voice = 2;  P[2].boost.mode = 2; P[2].dly.on = 1; P[2].dly.mode = 0; P[2].dly.ms = 450.f;
  P[2].dly.mix = 0.24f; P[2].rev.type = 2; P[2].rev.mix = 0.16f; P[2].out.exprTarget = pedal::kExprWah;
  // bank 2 - Mesa
  name(P[3], "MK CLEAN");  P[3].pre.voice = 5;  P[3].gate.on = 0; P[3].comp.on = 1; P[3].mod.type = 4; P[3].mod.mix = 0.5f;
  P[3].rev.type = 3; P[3].rev.mix = 0.2f;
  name(P[4], "MK RHYTHM"); P[4].pre.voice = 6;  P[4].gate.thrDb = -58.f; P[4].boost.mode = 2; P[4].rev.type = 3; P[4].rev.mix = 0.1f;
  name(P[5], "MK LEAD");   P[5].pre.voice = 7;  P[5].boost.mode = 2; P[5].dly.on = 1; P[5].dly.mode = 2; P[5].dly.ms = 420.f;
  P[5].dly.mix = 0.22f; P[5].rev.type = 2; P[5].rev.mix = 0.15f;
  // bank 3 - Bogner
  name(P[6], "BG CLEAN");  P[6].pre.voice = 9;  P[6].gate.on = 0; P[6].mod.type = 5; P[6].mod.rateHz = 4.5f; P[6].mod.depth = 0.6f;
  P[6].rev.type = 2; P[6].rev.mix = 0.25f;
  name(P[7], "BG NOON");   P[7].pre.voice = 21; P[7].dly.on = 1; P[7].dly.mode = 2; P[7].dly.ms = 420.f; P[7].dly.mix = 0.2f;
  P[7].rev.mix = 0.18f;
  name(P[8], "BG BASHER"); P[8].pre.voice = 13; P[8].gate.thrDb = -56.f; P[8].boost.mode = 2; P[8].rev.type = 3; P[8].rev.mix = 0.08f;
  // bank 4 - Bogner leads
  name(P[9], "CLOVER");    P[9].pre.voice = 15; P[9].dly.on = 1; P[9].dly.sync = 3; P[9].dly.ping = 1; P[9].dly.mix = 0.25f;
  name(P[10], "DARKNESS"); P[10].pre.voice = 17; P[10].gate.thrDb = -56.f; P[10].rev.type = 3; P[10].rev.mix = 0.1f;
  name(P[11], "ROSEMARY"); P[11].pre.voice = 22; P[11].dly.on = 1; P[11].dly.mode = 1; P[11].dly.ms = 520.f; P[11].dly.mix = 0.22f;
  P[11].rev.type = 2; P[11].rev.mix = 0.2f;
  s.size = sizeof(Store);
  s.crc = storeCrc(s);
}

bool storeLoad(Store& s) {
  memcpy(&s, _EEPROM_start, sizeof(Store));
  if (s.magic == kStoreMagic && s.version == 1 && s.size == sizeof(Store) && s.crc == storeCrc(s)) return true;
  storeFactory(s);
  return false;
}

bool storeSave(Store& s) {
  s.size = sizeof(Store);
  s.crc = storeCrc(s);
  memset(s_sector, 0xFF, sizeof(s_sector));
  memcpy(s_sector, &s, sizeof(Store));
  // 1) silence the output (5 ms fade on core 1)
  g_muteReq = 1;
  const uint32_t t0 = millis();
  while (g_audioUp && !g_muted && millis() - t0 < 100) tight_loop_contents();
  // 2) park core 1 in RAM with its interrupts off, 3) erase + program from RAM
  const uint32_t off = (uint32_t)(uintptr_t)_EEPROM_start - XIP_BASE;
  noInterrupts();
  rp2040.idleOtherCore();
  writeSector(off, s_sector, clk::flashTiming());
  rp2040.resumeOtherCore();
  interrupts();
  g_muteReq = 0;
  return memcmp(_EEPROM_start, &s, sizeof(Store)) == 0;   // read back through XIP
}
