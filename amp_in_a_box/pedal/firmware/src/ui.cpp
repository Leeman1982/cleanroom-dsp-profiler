// ui.cpp - core 0 user interface.
//
// 4-encoder board (Pedal_DSP_Gtr):         1-encoder board (BOARD_CUSTOM default):
//   ENC1 turn  voice                          HOME : turn = scene, press = edit, hold = bypass
//   ENC1 press HOME <-> EDIT, hold: GLOBAL    EDIT : press = select/value, turn = move/change,
//   ENC2 turn  parameter, press: next page           hold = save scene + back to HOME
//   ENC3 turn  value, press: section on/off, hold: fine steps
//   ENC4 turn  drive, hold: SAVE scene
//   FS1..3     scene 1..3 of the bank (hold FS1 / FS3: bank down / up)
//   FS4        tap tempo, hold: bypass
#include "ui.h"
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Adafruit_NeoPixel.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "board.h"
#include "clocks.h"
#include "params.h"
#include "shared.h"
#include "storage.h"

namespace {

// ================================================================ input scan (2 kHz timer IRQ) ======
constexpr int kDetentSteps = 4;     // quadrature transitions per detent (EC11: 4; half-step parts: 2)
constexpr int kEncDir = 1;          // -1 if the encoders count the wrong way
constexpr uint32_t kHoldMs = 700;
const int8_t kQuad[16] = {0, -1, 1, 0, 1, 0, 0, -1, -1, 0, 0, 1, 0, 1, -1, 0};

struct Enc { volatile int32_t count = 0; uint8_t state = 0; int8_t acc = 0; int32_t seen = 0; };
struct Btn {
  uint8_t integ = 0; bool stable = false, longSent = false; uint32_t downMs = 0;
  volatile uint8_t nPress = 0, nRelease = 0, nLong = 0;   // event counters (IRQ writes, loop reads)
  uint8_t sPress = 0, sRelease = 0, sLong = 0;
  bool shortPending = false;
};
Enc s_enc[4];
Btn s_eb[4], s_fs[4];
repeating_timer_t s_timer;
volatile uint32_t s_tick = 0;      // 0.5 ms

void btnScan(Btn& b, bool down, uint32_t nowMs) {
  if (down) { if (b.integ < 10) ++b.integ; } else if (b.integ) --b.integ;     // 5 ms integrator
  if (!b.stable && b.integ == 10) { b.stable = true; b.downMs = nowMs; b.longSent = false; b.nPress = b.nPress + 1; }
  else if (b.stable && b.integ == 0) { b.stable = false; b.nRelease = b.nRelease + 1; }
  if (b.stable && !b.longSent && nowMs - b.downMs >= kHoldMs) { b.longSent = true; b.nLong = b.nLong + 1; }
}

bool scanIrq(repeating_timer_t*) {
  const uint32_t g = gpio_get_all();
  s_tick = s_tick + 1;
  const uint32_t now = s_tick / 2;
  for (int i = 0; i < board::kNumEnc; ++i) {
    Enc& e = s_enc[i];
    const uint32_t ab = ((g >> board::kEncA[i]) & 1u) << 1 | ((g >> board::kEncB[i]) & 1u);
    e.state = (uint8_t)(((e.state << 2) | ab) & 15u);
    e.acc += kQuad[e.state];
    if (e.acc >= kDetentSteps) { e.acc -= kDetentSteps; e.count = e.count + kEncDir; }
    else if (e.acc <= -kDetentSteps) { e.acc += kDetentSteps; e.count = e.count - kEncDir; }
    if (board::kEncSw[i] >= 0) btnScan(s_eb[i], !((g >> board::kEncSw[i]) & 1u), now);
  }
  for (int i = 0; i < board::kNumFs; ++i) btnScan(s_fs[i], !((g >> board::kFs[i]) & 1u), now);
  return true;
}

int encTake(int i) {                 // detents since last call, with acceleration
  const int32_t c = s_enc[i].count;
  int d = (int)(c - s_enc[i].seen);
  s_enc[i].seen = c;
  if (d > 2 || d < -2) d *= 3;
  return d;
}
// events: short press (fires on release if no hold happened), hold (fires once at kHoldMs), press (on down)
struct Ev { bool press, shortp, hold; };
Ev btnTake(Btn& b) {
  Ev e = {false, false, false};
  if (b.nPress != b.sPress) { b.sPress = b.nPress; e.press = true; b.shortPending = true; }
  if (b.nLong != b.sLong) { b.sLong = b.nLong; e.hold = true; b.shortPending = false; }
  if (b.nRelease != b.sRelease) { b.sRelease = b.nRelease; if (b.shortPending) e.shortp = true; b.shortPending = false; }
  return e;
}

// ================================================================ state =============================
Adafruit_SSD1306 s_oled(128, 64, &Wire, -1);
Adafruit_NeoPixel s_px(1, board::kNeoPixel >= 0 ? board::kNeoPixel : 0, NEO_GRB + NEO_KHZ800);
bool s_oledOk = false;

Store s_store;
pedal::Patch s_edit;                // live edit buffer of the current scene
pedal::LiveCtl s_live;
int s_scene = 0;
bool s_dirty = false, s_publish = true, s_redraw = true;
enum View : uint8_t { kHome, kEdit } s_view = kHome;
int s_page = 0, s_row = 0;          // s_page == kNumPages: GLOBAL page
bool s_fine = false, s_valueMode = false;
char s_msg[22] = "";
uint32_t s_msgUntil = 0, s_lastDraw = 0, s_lastPots = 0;
uint32_t s_tapT[4] = {0, 0, 0, 0};
int s_tapN = 0;
uint32_t s_tapAnchor = 0;
float s_master = -1.f, s_exprRaw = 0.f, s_masterPub = -1.f, s_exprPub = -2.f;
float s_inPkDb = -99.f;

void popup(const char* m, uint32_t ms = 900) {
  snprintf(s_msg, sizeof s_msg, "%s", m);
  s_msgUntil = millis() + ms;
  s_redraw = true;
}

void changed() { s_dirty = true; s_publish = true; s_redraw = true; }

void loadScene(int idx) {
  s_scene = (idx % kScenes + kScenes) % kScenes;
  s_edit = s_store.scenes[s_scene];
  s_store.g.lastScene = (uint8_t)s_scene;
  s_dirty = false; s_publish = true; s_redraw = true;
}

void saveAll(const char* what) {
  const bool ok = storeSave(s_store);
  char b[22];
  snprintf(b, sizeof b, ok ? "%s SAVED" : "%s FAILED", what);
  popup(b, 1200);
}

void saveScene() {
  s_store.scenes[s_scene] = s_edit;
  s_store.g.lastScene = (uint8_t)s_scene;
  s_dirty = false;
  saveAll("SCENE");
}

void tap() {
  const uint32_t now = millis();
  if (s_tapN && now - s_tapT[(s_tapN - 1) & 3] > 2000) s_tapN = 0;
  s_tapT[s_tapN & 3] = now;
  ++s_tapN;
  if (s_tapN >= 2) {
    const int n = s_tapN > 4 ? 3 : s_tapN - 1;
    const uint32_t first = s_tapT[(s_tapN - 1 - n) & 3], last = s_tapT[(s_tapN - 1) & 3];
    const float ms = (float)(last - first) / (float)n;
    if (ms > 100.f && ms < 2000.f) {
      s_live.tapMs = ms; s_tapAnchor = now; s_publish = true;
      char b[22]; snprintf(b, sizeof b, "TAP %.0f BPM", 60000.f / ms); popup(b, 600);
    }
  }
}

void setBypass(bool on) { s_live.bypass = on; s_publish = true; popup(on ? "BYPASS" : "ACTIVE", 600); }

// ---- GLOBAL page (settings outside the scenes)
constexpr int kGlobalRows = 6;
const char* const kGlobalName[kGlobalRows] = {"In trim", "Exp pedal", "Exp heel", "Exp toe", "Save glob", "Factory"};

void globalFormat(int r, char* b, int n) {
  switch (r) {
    case 0: snprintf(b, n, "%+.1fdB", s_store.g.inputTrimDb); break;
    case 1: snprintf(b, n, "%s", s_store.g.exprOn ? "On" : "Off"); break;
    case 2: snprintf(b, n, "%.2f set", s_store.g.exprHeel); break;
    case 3: snprintf(b, n, "%.2f set", s_store.g.exprToe); break;
    case 4: snprintf(b, n, "press"); break;
    default: snprintf(b, n, "hold"); break;
  }
}
void globalTurn(int r, int d) {
  if (r == 0) {
    s_store.g.inputTrimDb = fminf(12.f, fmaxf(-12.f, s_store.g.inputTrimDb + 0.5f * (float)d));
    s_live.inputTrimDb = s_store.g.inputTrimDb; s_publish = true;
  } else if (r == 1 && d) {
    s_store.g.exprOn = !s_store.g.exprOn; s_exprPub = -2.f;
  }
}
void globalPress(int r) {
  if (r == 2) s_store.g.exprHeel = s_exprRaw;
  else if (r == 3) s_store.g.exprToe = s_exprRaw;
  else if (r == 4) saveAll("GLOBAL");
}
void globalHold(int r) {
  if (r == 5) { storeFactory(s_store); saveAll("FACTORY"); loadScene(0); }
}

int rowsOf(int page) { return page < kNumPages ? kPages[page].n : kGlobalRows; }

void moveCursor(int d) {
  while (d > 0) { if (++s_row >= rowsOf(s_page)) { s_row = 0; s_page = (s_page + 1) % (kNumPages + 1); } --d; }
  while (d < 0) { if (--s_row < 0) { s_page = (s_page + kNumPages) % (kNumPages + 1); s_row = rowsOf(s_page) - 1; } ++d; }
  s_redraw = true;
}

void changeValue(int d) {
  if (!d) return;
  if (s_page == kNumPages) { globalTurn(s_row, d); s_redraw = true; return; }
  paramStep(s_edit, kPages[s_page].params[s_row], d, s_fine);
  changed();
}

void pressValue() {
  if (s_page == kNumPages) { globalPress(s_row); s_redraw = true; return; }
  pageToggle(s_edit, kPages[s_page]);
  changed();
}

// ================================================================ controls ===========================
void handleControls() {
  if (board::kNumEnc >= 4) {
    const int dv = encTake(0), dp = encTake(1), dx = encTake(2), dd = encTake(3);
    if (dv) { paramStep(s_edit, kPages[0].params[0], dv, false); changed(); if (s_view == kEdit) popup(audioVoiceName(s_edit.pre.voice), 700); }
    if (dp) { if (s_view == kHome) s_view = kEdit; moveCursor(dp); }
    if (dx) { if (s_view == kHome) s_view = kEdit; changeValue(dx); }
    if (dd) { paramStep(s_edit, kPages[0].params[1], dd, false); changed();
              char b[22]; snprintf(b, sizeof b, "DRIVE %+.1fdB", s_edit.pre.driveDb); popup(b, 600); }
    const Ev e0 = btnTake(s_eb[0]), e1 = btnTake(s_eb[1]), e2 = btnTake(s_eb[2]), e3 = btnTake(s_eb[3]);
    if (e0.shortp) { s_view = s_view == kHome ? kEdit : kHome; s_redraw = true; }
    if (e0.hold) { s_view = kEdit; s_page = kNumPages; s_row = 0; s_redraw = true; }
    if (e1.shortp) { s_page = (s_page + 1) % (kNumPages + 1); s_row = 0; s_view = kEdit; s_redraw = true; }
    if (e2.shortp) pressValue();
    if (e2.hold) { if (s_page == kNumPages) globalHold(s_row); else { s_fine = !s_fine; popup(s_fine ? "FINE" : "COARSE", 500); } }
    if (e3.hold) saveScene();
  } else {
    const int d = encTake(0);
    const Ev e = btnTake(s_eb[0]);
    if (s_view == kHome) {
      if (d) loadScene(s_scene + d);
      if (e.shortp) { s_view = kEdit; s_valueMode = false; s_redraw = true; }
      if (e.hold) setBypass(!s_live.bypass);
    } else {
      if (d) { if (s_valueMode) changeValue(d); else moveCursor(d); }
      if (e.shortp) {
        if (s_page == kNumPages && s_valueMode) globalPress(s_row);
        s_valueMode = !s_valueMode; s_redraw = true;
      }
      if (e.hold) {
        if (s_page == kNumPages && s_row == 5) globalHold(s_row);
        else { saveScene(); s_view = kHome; }
      }
    }
  }
  // footswitches
  const int bank = s_scene / kScenesPerBank;
  for (int i = 0; i < board::kNumFs && i < 3; ++i) {
    const Ev e = btnTake(s_fs[i]);
    if (e.press) loadScene(bank * kScenesPerBank + i);
    if (e.hold && i == 0) loadScene(((bank + kBanks - 1) % kBanks) * kScenesPerBank);
    if (e.hold && i == 2) loadScene(((bank + 1) % kBanks) * kScenesPerBank);
  }
  if (board::kNumFs >= 4) {
    const Ev e = btnTake(s_fs[3]);
    if (e.press) tap();
    if (e.hold) setBypass(!s_live.bypass);
  }
}

void readPots() {
  const uint32_t now = millis();
  if (now - s_lastPots < 5) return;
  s_lastPots = now;
  if (board::kPotMaster >= 0) {
    const float x = (float)analogRead(board::kPotMaster) / 4095.f;
    s_master = s_master < 0.f ? x : s_master + 0.15f * (x - s_master);
    if (fabsf(s_master - s_masterPub) > 0.004f) {
      s_masterPub = s_master;
      // audio taper: 0 dB at full, -50 dB at 2 %, mute below 1 %
      s_live.master = s_master < 0.01f ? 0.f : powf(10.f, -2.5f * (1.f - s_master));
      s_publish = true;
    }
  }
  if (board::kPotExpr >= 0) {
    const float x = (float)analogRead(board::kPotExpr) / 4095.f;
    s_exprRaw += 0.2f * (x - s_exprRaw);
    float e = -1.f;
    if (s_store.g.exprOn) {
      const float span = s_store.g.exprToe - s_store.g.exprHeel;
      e = fabsf(span) > 0.05f ? (s_exprRaw - s_store.g.exprHeel) / span : 0.f;
      e = fminf(1.f, fmaxf(0.f, e));
    }
    if (fabsf(e - s_exprPub) > 0.004f) { s_exprPub = e; s_live.expr = e; s_publish = true; }
  }
}

// ================================================================ display ===========================
void text(int x, int y, const char* s, int size = 1, bool inv = false) {
  s_oled.setTextSize(size);
  s_oled.setTextColor(inv ? SSD1306_BLACK : SSD1306_WHITE, inv ? SSD1306_WHITE : SSD1306_BLACK);
  s_oled.setCursor(x, y);
  s_oled.print(s);
}

void drawHome() {
  char b[32];
  const int bank = s_scene / kScenesPerBank, slot = s_scene % kScenesPerBank;
  snprintf(b, sizeof b, "BANK %d  %c%s", bank + 1, 'A' + slot, s_dirty ? " *" : "");
  text(0, 0, b);
  if (s_live.bypass) text(104, 0, "BYP", 1, true);
  text(0, 11, s_edit.name, 2);
  snprintf(b, sizeof b, "%s%s", audioVoiceName(s_edit.pre.voice), audioVoiceExperimental(s_edit.pre.voice) ? "?" : "");
  text(0, 30, b);
  snprintf(b, sizeof b, "DRV%+5.1f LVL%+5.1f", s_edit.pre.driveDb, s_edit.pre.levelDb);
  text(0, 40, b);
  // section flags
  static const char* const tag[] = {"GT", "CP", "WH", "BS", "EQ", "MD", "DL", "RV"};
  static const int page[] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 0; i < 8; ++i) text(i * 16, 48, tag[i], 1, pageEnabled(s_edit, kPages[page[i]]));
  // status line: DSP load, input peak, tempo
  const float ld = g_meters.load * 100.f;
  if (s_live.tapMs > 0.f) snprintf(b, sizeof b, "DSP%3.0f%% IN%4.0f %3.0fbpm", ld, s_inPkDb, 60000.f / s_live.tapMs);
  else snprintf(b, sizeof b, "DSP%3.0f%% IN%4.0fdB", ld, s_inPkDb);
  text(0, 57, b);
}

void drawEdit() {
  char b[48], v[24];
  const bool global = s_page == kNumPages;
  const char* title = global ? "GLOBAL" : kPages[s_page].title;
  snprintf(b, sizeof b, " %-8s", title);
  text(0, 0, b, 1, true);
  if (!global && kPages[s_page].enableOff >= 0) text(92, 0, pageEnabled(s_edit, kPages[s_page]) ? "ON " : "OFF", 1, true);
  if (s_fine) text(116, 0, "f", 1, true);
  const int rows = rowsOf(s_page);
  const int first = s_row < 2 ? 0 : (s_row > rows - 3 ? (rows > 5 ? rows - 5 : 0) : s_row - 2);
  for (int k = 0; k < 5 && first + k < rows; ++k) {
    const int r = first + k;
    if (global) globalFormat(r, v, sizeof v);
    else paramFormat(s_edit, kPages[s_page].params[r], v, sizeof v);
    const char* nm = global ? kGlobalName[r] : kPages[s_page].params[r].name;
    const int vl = (int)strlen(v);                      // 21 columns: name left, value right
    if (vl > 15) snprintf(b, sizeof b, "%.21s", v);     // long voice names: value only
    else snprintf(b, sizeof b, "%-*.*s%s", 21 - vl, 21 - vl, nm, v);
    const bool sel = r == s_row;
    text(0, 11 + 10 * k, b, 1, sel && (board::kNumEnc >= 4 || !s_valueMode));
    if (sel && board::kNumEnc < 4 && s_valueMode) s_oled.drawRect(52, 10 + 10 * k, 76, 10, SSD1306_WHITE);
  }
}

void draw() {
  s_oled.clearDisplay();
  if (s_view == kHome) drawHome(); else drawEdit();
  if (millis() < s_msgUntil) {
    const int w = 6 * (int)strlen(s_msg) + 8;
    const int x = (128 - w) / 2;
    s_oled.fillRect(x, 22, w, 16, SSD1306_BLACK);
    s_oled.drawRect(x, 22, w, 16, SSD1306_WHITE);
    text(x + 4, 26, s_msg);
  }
  s_oled.display();
}

void updatePixel() {
  if (board::kNeoPixel < 0) return;
  static uint32_t last = 0;
  uint32_t c;
  const int slot = s_scene % kScenesPerBank;
  if (s_live.bypass) c = s_px.Color(0, 0, 24);
  else c = slot == 0 ? s_px.Color(0, 30, 0) : slot == 1 ? s_px.Color(30, 14, 0) : s_px.Color(30, 0, 0);
  if (s_live.tapMs > 0.f && s_edit.dly.on && (uint32_t)(millis() - s_tapAnchor) % (uint32_t)s_live.tapMs < 30u) c = s_px.Color(40, 40, 40);
  if (g_meters.inClip) c = s_px.Color(60, 60, 60);
  if (c != last) { s_px.setPixelColor(0, c); s_px.show(); last = c; }
}

}  // namespace

// ================================================================ entry points ======================
void uiBegin() {
  for (int i = 0; i < board::kNumEnc; ++i) {
    pinMode(board::kEncA[i], INPUT_PULLUP);
    pinMode(board::kEncB[i], INPUT_PULLUP);
    if (board::kEncSw[i] >= 0) pinMode(board::kEncSw[i], INPUT_PULLUP);
  }
  for (int i = 0; i < board::kNumFs; ++i) pinMode(board::kFs[i], INPUT_PULLUP);
  analogReadResolution(12);

  storeLoad(s_store);
  s_live = pedal::LiveCtl();
  s_live.inputTrimDb = s_store.g.inputTrimDb;
  loadScene(s_store.g.lastScene < kScenes ? s_store.g.lastScene : 0);
  readPots();
  publishPatch(s_edit, s_live);      // core 1 waits for this before starting I2S
  s_publish = false;

  add_repeating_timer_us(-500, scanIrq, nullptr, &s_timer);

  Wire.setSDA(board::kOledSda);
  Wire.setSCL(board::kOledScl);
  s_oledOk = s_oled.begin(SSD1306_SWITCHCAPVCC, board::kOledAddr);
  if (board::kNeoPixel >= 0) { s_px.begin(); s_px.setBrightness(255); }
  char b[22];
  snprintf(b, sizeof b, clk::overclocked() ? "307.2MHz 48k" : "150MHz 48.8k");
  popup(b, 1500);
}

void uiLoop() {
  handleControls();
  readPots();
  if (s_publish) { publishPatch(s_edit, s_live); s_publish = false; }
  updatePixel();
  const uint32_t now = millis();
  const uint32_t period = s_redraw ? 40 : 150;      // meters refresh slower than edits
  if (s_oledOk && now - s_lastDraw >= period) {
    const float pk = g_meters.inPeak;
    g_meters.inPeak = 0.f;
    s_inPkDb = pk > 1e-5f ? 20.f * log10f(pk) : -99.f;
    if (g_meters.inClip && now >= s_msgUntil) { popup("INPUT CLIP", 400); g_meters.inClip = 0; }
    s_lastDraw = now;
    s_redraw = false;
    draw();
  }
  static uint32_t lastLog = 0;
  if (Serial && now - lastLog > 2000) {
    lastLog = now;
    Serial.printf("sys %lu Hz fs %.3f  dsp %.1f%% peak %.1f%% (A core1 %.1f%%, B core0 %.1f%%)  overruns %lu  voice %u\n",
                  (unsigned long)clk::sysHz(), clk::sampleRate(), 100.f * g_meters.load, 100.f * g_meters.loadPeak,
                  100.f * g_meters.loadA, 100.f * g_meters.loadB, (unsigned long)g_meters.overruns, (unsigned)g_meters.voice);
  }
}
