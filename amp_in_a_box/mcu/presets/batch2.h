// Generated: all batch-2 presets (Mesa Mark IIC x4, Bogner Uberschall Rev Blue x15). Each has a 256-tap FIR -> use Engine<256>.
#pragma once
#include "../ampbox.hpp"
#include "bogner_anthem_lead.h"
#include "bogner_basher_lead.h"
#include "bogner_blue_lights_lead.h"
#include "bogner_clover_lead.h"
#include "bogner_cookie_clean.h"
#include "bogner_cookie_lead.h"
#include "bogner_darkness_lead.h"
#include "bogner_glazed_lead.h"
#include "bogner_holly_rocks_lead.h"
#include "bogner_instant_gratification_clean.h"
#include "bogner_instant_gratification_lead.h"
#include "bogner_noon_clean.h"
#include "bogner_noon_lead.h"
#include "bogner_rosemary_lead.h"
#include "bogner_striptaser_lead.h"
#include "mesa_black_album.h"
#include "mesa_justice.h"
#include "mesa_master_of_puppets.h"
#include "mesa_phantom_clean.h"
namespace ampbox_presets {
static const struct { const char* n; const ampbox::Preset* p; } kBatch2[] = {
  {"bogner_anthem_lead", &bogner_anthem_lead},
  {"bogner_basher_lead", &bogner_basher_lead},
  {"bogner_blue_lights_lead", &bogner_blue_lights_lead},
  {"bogner_clover_lead", &bogner_clover_lead},
  {"bogner_cookie_clean", &bogner_cookie_clean},
  {"bogner_cookie_lead", &bogner_cookie_lead},
  {"bogner_darkness_lead", &bogner_darkness_lead},
  {"bogner_glazed_lead", &bogner_glazed_lead},
  {"bogner_holly_rocks_lead", &bogner_holly_rocks_lead},
  {"bogner_instant_gratification_clean", &bogner_instant_gratification_clean},
  {"bogner_instant_gratification_lead", &bogner_instant_gratification_lead},
  {"bogner_noon_clean", &bogner_noon_clean},
  {"bogner_noon_lead", &bogner_noon_lead},
  {"bogner_rosemary_lead", &bogner_rosemary_lead},
  {"bogner_striptaser_lead", &bogner_striptaser_lead},
  {"mesa_black_album", &mesa_black_album},
  {"mesa_justice", &mesa_justice},
  {"mesa_master_of_puppets", &mesa_master_of_puppets},
  {"mesa_phantom_clean", &mesa_phantom_clean}};
}
