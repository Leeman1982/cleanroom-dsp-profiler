// Host test / benchmark harness for ampbox.hpp.
//   g++ -O2 -std=c++14 -DPRESET_HEADER='"presets/up_rock.h"' -DPRESET_NAME=up_rock test_engine.cpp -o test_engine
//   ./test_engine in.f32 out.f32 [aa=0|1]      (raw little-endian float32 mono, 48 kHz)
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <vector>
#include "ampbox.hpp"
#include PRESET_HEADER

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in.f32 out.f32 [aa]\n", argv[0]); return 1; }
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror("in"); return 1; }
  std::vector<float> x;
  float v;
  while (fread(&v, 4, 1, f) == 1) x.push_back(v);
  fclose(f);
  std::vector<float> y(x.size());
  static ampbox::Engine<512> eng;
  eng.setPreset(&ampbox_presets::PRESET_NAME);
  eng.setAntiAlias(argc > 3 && atoi(argv[3]) ? ampbox::AA::ADAA1 : ampbox::AA::None);
  auto t0 = std::chrono::high_resolution_clock::now();
  eng.process(x.data(), y.data(), (int)x.size());
  auto t1 = std::chrono::high_resolution_clock::now();
  double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / x.size();
  FILE* g = fopen(argv[2], "wb");
  fwrite(y.data(), 4, y.size(), g);
  fclose(g);
  fprintf(stderr, "%zu samples, %.1f ns/sample on host (budget @48k: 20833 ns)\n", x.size(), ns);
  return 0;
}
