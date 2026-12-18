#include "shared.h"
#include <string.h>
#include <Arduino.h>
#include <hardware/sync.h>

Meters g_meters;
volatile uint8_t g_muteReq = 0, g_muted = 0, g_audioUp = 0;

namespace {
volatile uint32_t s_seq = 0;      // odd while core 0 is writing
pedal::Patch s_patch;
pedal::LiveCtl s_live;
}

void publishPatch(const pedal::Patch& p, const pedal::LiveCtl& lc) {
  const uint32_t q = s_seq;
  s_seq = q + 1;
  __dmb();
  memcpy(&s_patch, &p, sizeof p);
  memcpy(&s_live, &lc, sizeof lc);
  __dmb();
  s_seq = q + 2;
}

// word copy in RAM: fetchPatch runs on the audio path of both cores, and libc memcpy lives in flash
template <typename T>
static inline void __attribute__((always_inline)) copyWords(T& dst, const T& src) {
  static_assert(sizeof(T) % 4 == 0 && alignof(T) >= 4, "word copy");
  uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
  const volatile uint32_t* s = reinterpret_cast<const volatile uint32_t*>(&src);   // volatile: no memcpy call
  for (unsigned i = 0; i < sizeof(T) / 4; ++i) d[i] = s[i];
}

bool __not_in_flash_func(fetchPatch)(pedal::Patch& p, pedal::LiveCtl& lc, uint32_t& seen) {
  const uint32_t q = s_seq;
  if (q == seen || (q & 1u)) return false;
  __dmb();
  copyWords(p, s_patch);
  copyWords(lc, s_live);
  __dmb();
  if (s_seq != q) return false;     // torn: core 0 wrote meanwhile, take it next block
  seen = q;
  return true;
}
