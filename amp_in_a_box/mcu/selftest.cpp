// Stability / sanity self-test for every shipped preset (host build):
//   g++ -O2 -std=c++14 -I . selftest.cpp -o selftest && ./selftest
// Checks: finite output, bounded output, silence decays (no limit cycles / DC runaway), ADAA on and off,
// preset switching mid-stream, and hot (+6 dBFS) input.
#include <math.h>
#include <stdio.h>
#include <initializer_list>
#include <vector>
#include "ampbox.hpp"
#include "presets/mid_clean.h"
#include "presets/up_rock.h"
#include "presets/up_more_gain.h"
#include "presets/up_sd1.h"
#include "presets/up_centaur.h"
#include "presets/mid_clean_lite.h"
#include "presets/up_rock_lite.h"
#include "presets/up_more_gain_lite.h"
#include "presets/up_sd1_lite.h"
#include "presets/up_centaur_lite.h"
#include "presets/batch2.h"

using namespace ampbox_presets;
static const struct { const char* n; const ampbox::Preset* p; } kAll[] = {
  {"mid_clean", &mid_clean}, {"up_rock", &up_rock}, {"up_more_gain", &up_more_gain}, {"up_sd1", &up_sd1},
  {"up_centaur", &up_centaur}, {"mid_clean_lite", &mid_clean_lite}, {"up_rock_lite", &up_rock_lite},
  {"up_more_gain_lite", &up_more_gain_lite}, {"up_sd1_lite", &up_sd1_lite}, {"up_centaur_lite", &up_centaur_lite}};

static ampbox::Engine<256> eng;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

int main() {
  const float fs = 48000.f;
  struct Item { const char* n; const ampbox::Preset* p; };
  std::vector<Item> all;
  for (auto& e : kAll) all.push_back({e.n, e.p});
  for (auto& e : kBatch2) all.push_back({e.n, e.p});
  for (auto& e : all) {
    for (int aa = 0; aa < 2; ++aa) {
      eng.setPreset(e.p);
      eng.setAntiAlias(aa ? ampbox::AA::ADAA1 : ampbox::AA::None);
      float peak = 0.f;
      for (float f0 : {41.f, 110.f, 440.f, 1760.f, 7000.f, 15000.f}) {
        for (float lvl : {0.001f, 0.05f, 0.3f, 2.0f}) {   // up to +6 dBFS
          for (int i = 0; i < 6000; ++i) {
            const float y = eng.tick(lvl * sinf(6.2831853f * f0 * i / fs));
            CHECK(isfinite(y), "%s aa=%d non-finite at f0=%g lvl=%g", e.n, aa, f0, lvl);
            if (fabsf(y) > peak) peak = fabsf(y);
          }
          float tail = 0.f;   // silence must decay
          for (int i = 0; i < 48000; ++i) { const float y = eng.tick(0.f); if (i > 40000) tail = fmaxf(tail, fabsf(y)); }
          CHECK(tail < 1e-3f, "%s aa=%d tail %g after f0=%g lvl=%g", e.n, aa, tail, f0, lvl);
        }
      }
      CHECK(peak < 3.0f, "%s aa=%d peak %g", e.n, aa, peak);
      printf("%-18s aa=%d  peak out %.3f  ok\n", e.n, aa, peak);
    }
  }
  // preset switching mid-stream stays finite
  for (int i = 0; i < 40000; ++i) {
    if (i % 1000 == 0) eng.setPreset(all[(i / 1000) % all.size()].p);
    const float y = eng.tick(0.3f * sinf(0.05f * i));
    CHECK(isfinite(y), "switch non-finite");
  }
  printf(fails ? "SELFTEST FAILED (%d)\n" : "SELFTEST PASSED\n", fails);
  return fails != 0;
}
