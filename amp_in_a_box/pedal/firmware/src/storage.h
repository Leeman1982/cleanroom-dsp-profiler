// storage.h - 12 scenes (4 banks x 3) + global settings in one 4 KB flash sector.
#pragma once
#include <stdint.h>
#include "pedal_patch.hpp"

constexpr int kBanks = 4, kScenesPerBank = 3, kScenes = kBanks * kScenesPerBank;

struct Globals {
  float inputTrimDb = 0.f;     // input calibration trim (all voices)
  uint8_t exprOn = 0;          // expression pedal fitted
  uint8_t lastScene = 0;
  uint8_t _r[2] = {0, 0};
  float exprHeel = 0.05f, exprToe = 0.95f;   // raw ADC fraction at heel / toe
};

constexpr uint32_t kStoreMagic = 0x31545350u;   // 'PST1'

struct Store {
  uint32_t magic = kStoreMagic;
  uint16_t version = 1, size = 0;
  Globals g;
  pedal::Patch scenes[kScenes];
  uint32_t crc = 0;
};
static_assert(sizeof(Store) <= 4096, "store must fit one flash sector");

void storeFactory(Store& s);
bool storeLoad(Store& s);          // false: flash empty/corrupt -> factory content
bool storeSave(Store& s);          // mutes audio, parks core 1, rewrites the sector
