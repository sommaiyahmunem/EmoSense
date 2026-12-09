#include <Wire.h>
#include <Adafruit_MLX90614.h>
#include "MAX30105.h"
#include <MPU9250_asukiaaa.h>
#include <driver/i2s.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

// =========================================================================
// 1. STRUCTURAL DECLARATIONS
// =========================================================================
enum PromptType { NONE, BREATHING, GROUNDING, CHECKIN, ENCOURAGEMENT, MESSAGE };

void startPrompt(PromptType type);
void showStartupAnimation();

PromptType currentPrompt = NONE;
int promptPhase  = 0;   // -1 = showing stress context (breathing only), 0 = inhale, 1 = hold, 2 = exhale
                        // (for MESSAGE: 0..N = current page index)
int breathCycle  = 0;
unsigned long phaseStart = 0;

const unsigned long GROUND_PHASE_MS = 5000;
const unsigned long SIMPLE_MSG_MS   = 8000;
const unsigned long CONTEXT_MS      = 2500;  // how long the "I noticed" screen stays up
const int BREATH_CYCLES = 2;

// Calm 4-2-6 breathing pattern: inhale 4s, hold 2s, exhale 6s.
const unsigned long BREATH_IN_MS   = 4000;
const unsigned long BREATH_HOLD_MS = 2000;
const unsigned long BREATH_OUT_MS  = 6000;

char stressContext[24] = "";  // personalised stress topic from Python

// ---- Custom message (personalized insight) — paginated OLED display ----
#define CUSTOM_MSG_MAXLEN 200
#define MSG_MAX_LINES     20
#define MSG_LINE_LEN      22   // 21 visible chars + null terminator
#define MSG_LINES_PER_PAGE 3
char customMessage[CUSTOM_MSG_MAXLEN + 1] = "";
char msgLines[MSG_MAX_LINES][MSG_LINE_LEN];
int  msgLineCount = 0;
const unsigned long MSG_PAGE_MS = 3800;  // time each page of text stays up
bool pendingMessage = false;
bool analyzing = false;
unsigned long analyzeStart = 0;
const unsigned long ANALYZE_TIMEOUT_MS = 180000; // 3 min safety fallback to idle
// =========================================================================
// 2. HARDWARE PINS AND BUS DECLARATIONS
// =========================================================================

// I2C Bus 1 — MLX90614 + OLED (100kHz)
#define SDA1 21
#define SCL1 22
TwoWire I2Cone = TwoWire(0);

// I2C Bus 2 — MAX30102 + MPU9250 (400kHz)
#define SDA2 18
#define SCL2 19
TwoWire I2Ctwo = TwoWire(1);

Adafruit_MLX90614 mlx = Adafruit_MLX90614();
MAX30105 monitor;
MPU9250_asukiaaa mpu;
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &I2Cone, -1);

// I2S Microphone
#define I2S_WS  25
#define I2S_SD  33
#define I2S_SCK 32
#define I2S_PORT I2S_NUM_0

#define AUDIO_SAMPLE_RATE   16000
#define AUDIO_CHUNK_SAMPLES 256

int32_t i2sReadBuf[AUDIO_CHUNK_SAMPLES];
int16_t audioSendBuf[AUDIO_CHUNK_SAMPLES];

unsigned long lastPhysioSample = 0;
const int physioIntervalMs = 25;

const uint8_t SYNC[2] = {0xAA, 0x55};

// RGB LED (Common Anode — inverted logic)
#define LED_R 4
#define LED_G 14
#define LED_B 12

void setLED(int r, int g, int b) {
  analogWrite(LED_R, 255 - r);
  analogWrite(LED_G, 255 - g);
  analogWrite(LED_B, 255 - b);
}

// =========================================================================
// 3. PROMPT STATE MACHINE
// =========================================================================

void startPrompt(PromptType type) {
  currentPrompt = type;
  breathCycle   = 0;
  phaseStart    = millis();

  if (type == BREATHING && strlen(stressContext) > 0) {
    promptPhase = -1;  // show context screen first, non-blocking
  } else {
    promptPhase = 0;
  }

  Serial.write(SYNC, 2);
  Serial.write('[');  // signal intervention start to Python
}

void updateBreathing() {
  unsigned long elapsed = millis() - phaseStart;

  // ---- non-blocking "I noticed <topic>" screen, shown once before breathing starts ----
  if (promptPhase == -1) {
    drawStressContext();
    if (elapsed >= CONTEXT_MS) {
      promptPhase = 0;
      phaseStart = millis();
    }
    return;
  }

  switch (promptPhase) {
    case 0:  // Inhale — 4 seconds
      if (elapsed == 0) {
        setLED(255, 0, 0);
      }

      drawBreathCircle(
        constrain((int)map(elapsed, 0, BREATH_IN_MS, 7, 22), 7, 22),
        "BREATHE IN"
      );

      if (elapsed >= BREATH_IN_MS) {
        promptPhase = 1;
        phaseStart = millis();
      }
      break;

    case 1:  // Hold — 2 seconds
      drawBreathCircle(22, "HOLD");
      setLED(180, 0, 60);

      if (elapsed >= BREATH_HOLD_MS) {
        promptPhase = 2;
        phaseStart = millis();
      }
      break;

    case 2:  // Exhale — 6 seconds
      if (elapsed == 0) setLED(0, 0, 255);

      drawBreathCircle(
        constrain((int)map(elapsed, 0, BREATH_OUT_MS, 22, 7), 7, 22),
        "BREATHE OUT"
      );

      if (elapsed >= BREATH_OUT_MS) {
        breathCycle++;

        if (breathCycle >= BREATH_CYCLES) {
          currentPrompt = NONE;
          Serial.write(SYNC, 2);
          Serial.write(']');
        } else {
          promptPhase = 0;
          phaseStart = millis();
        }
      }
      break;
  }
}

// =========================================================================
// OLED UI — MINIMAL TAMAGOTCHI COMPANION
// =========================================================================

void uiCenterText(const char* text, int y) {
  int w = strlen(text) * 6;
  int x = (SCREEN_WIDTH - w) / 2;
  if (x < 0) x = 0;
  display.setCursor(x, y);
  display.println(text);
}

// -------------------------------------------------------------------------
// Tiny pixel companion
// mood:
//   0 = calm, 1 = happy, 2 = breathing in, 3 = holding, 4 = breathing out,
//   5 = listening, 6 = complete, 7/8 = look left/right, 9 = touch,
//   10 = encouraging, 11/12 = listen left/right
// -------------------------------------------------------------------------

void drawCompanion(int x, int y, int mood, bool frame) {
  int bob = frame ? 1 : 0;

  display.drawFastHLine(x + 5, y + 21, 14, SSD1306_WHITE);
  display.fillRoundRect(x + 4, y + bob, 16, 17, 4, SSD1306_WHITE);
  display.fillRect(x + 6, y - 1 + bob, 4, 3, SSD1306_WHITE);
  display.fillRect(x + 14, y - 1 + bob, 4, 3, SSD1306_WHITE);

  if (mood == 3) {
    display.drawFastHLine(x + 7, y + 7 + bob, 3, SSD1306_BLACK);
    display.drawFastHLine(x + 14, y + 7 + bob, 3, SSD1306_BLACK);
  }
  else if (mood == 6) {
    display.drawPixel(x + 8, y + 7 + bob, SSD1306_BLACK);
    display.drawPixel(x + 15, y + 7 + bob, SSD1306_BLACK);
    display.drawPixel(x + 9, y + 6 + bob, SSD1306_BLACK);
    display.drawPixel(x + 14, y + 6 + bob, SSD1306_BLACK);
  }
  else if (mood == 7 || mood == 8) {
    int shift = mood == 7 ? -1 : 1;
    display.fillRect(x + 7 + shift, y + 6 + bob, 3, 4, SSD1306_BLACK);
    display.fillRect(x + 14 + shift, y + 6 + bob, 3, 4, SSD1306_BLACK);
  }
  else if (mood == 5 || mood == 11 || mood == 12) {
    if (mood == 11 || mood == 12) {
      int shift = mood == 11 ? -1 : 1;
      display.drawFastHLine(x + 7 + shift, y + 7 + bob, 3, SSD1306_BLACK);
      display.drawFastHLine(x + 14 + shift, y + 7 + bob, 3, SSD1306_BLACK);
    } else {
      display.drawFastHLine(x + 7, y + 7 + bob, 3, SSD1306_BLACK);
      display.drawFastHLine(x + 14, y + 7 + bob, 3, SSD1306_BLACK);
    }
    display.drawPixel(x + 2, y + 7 + bob, SSD1306_WHITE);
    display.drawPixel(x + 21, y + 7 + bob, SSD1306_WHITE);
  }
  else if (mood == 9) {
    display.fillRect(x + 7, y + 7 + bob, 3, 3, SSD1306_BLACK);
    display.fillRect(x + 14, y + 7 + bob, 3, 3, SSD1306_BLACK);
  }
  else if (mood == 10) {
    display.drawLine(x + 7, y + 8 + bob, x + 9, y + 6 + bob, SSD1306_BLACK);
    display.drawLine(x + 9, y + 6 + bob, x + 10, y + 8 + bob, SSD1306_BLACK);
    display.drawLine(x + 14, y + 8 + bob, x + 15, y + 6 + bob, SSD1306_BLACK);
    display.drawLine(x + 15, y + 6 + bob, x + 17, y + 8 + bob, SSD1306_BLACK);
  }
  else {
    display.fillRect(x + 7, y + 6 + bob, 3, 4, SSD1306_BLACK);
    display.fillRect(x + 14, y + 6 + bob, 3, 4, SSD1306_BLACK);
  }

  if (mood == 2) {
    display.fillRect(x + 10, y + 12 + bob, 4, 2, SSD1306_BLACK);
  }
  else if (mood == 4) {
    display.drawFastHLine(x + 10, y + 13 + bob, 4, SSD1306_BLACK);
  }
  else if (mood == 6 || mood == 10) {
    display.drawPixel(x + 9, y + 13 + bob, SSD1306_BLACK);
    display.drawFastHLine(x + 10, y + 14 + bob, 4, SSD1306_BLACK);
    display.drawPixel(x + 14, y + 13 + bob, SSD1306_BLACK);
  }
  else if (mood == 9) {
    display.drawRect(x + 10, y + 12 + bob, 4, 3, SSD1306_BLACK);
  }
  else {
    display.drawFastHLine(x + 11, y + 13 + bob, 2, SSD1306_BLACK);
  }

  if (mood == 1 || mood == 6 || mood == 10) {
    display.drawPixel(x + 5, y + 11 + bob, SSD1306_BLACK);
    display.drawPixel(x + 18, y + 11 + bob, SSD1306_BLACK);
  }

  if (mood == 9) {
    display.drawLine(x + 20, y + 13 + bob, x + 23, y + 16 + bob, SSD1306_WHITE);
    display.fillCircle(x + 23, y + 16 + bob, 2, SSD1306_WHITE);
  }
  else if (mood == 10) {
    display.drawLine(x + 5, y + 13 + bob, x + 2, y + 10 + bob, SSD1306_WHITE);
    display.drawLine(x + 19, y + 13 + bob, x + 22, y + 10 + bob, SSD1306_WHITE);
  }
}

// -------------------------------------------------------------------------
// STARTUP ANIMATION
// -------------------------------------------------------------------------
// A simple, playful startup: EMOSENSE appears while the mascot gently
// bounces three times. No other UI or device logic is changed.
// -------------------------------------------------------------------------
void showStartupAnimation() {
  const int groundY = 36;
  const int jumpY = 29;

  for (int hop = 0; hop < 3; hop++) {

    // Jump upward.
    for (int y = groundY; y >= jumpY; y -= 2) {
      display.clearDisplay();

      display.setTextSize(1);
      display.setTextColor(SSD1306_WHITE);
      uiCenterText("EMOSENSE", 8);

      drawCompanion(52, y, 1, false);

      display.display();
      delay(30);
    }

    // Tiny pause at the top.
    delay(90);

    // Come back down.
    for (int y = jumpY; y <= groundY; y += 2) {
      display.clearDisplay();

      display.setTextSize(1);
      display.setTextColor(SSD1306_WHITE);
      uiCenterText("EMOSENSE", 8);

      drawCompanion(52, y, 1, true);

      display.display();
      delay(30);
    }

    // Small landing pause.
    delay(100);
  }

  // Leave the mascot settled before the normal UI starts.
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  uiCenterText("EMOSENSE", 8);
  drawCompanion(52, groundY, 0, false);
  display.display();

  delay(300);
}

void uiTinyHeader(const char* state) {
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(3, 1);
  display.println("EMOSENSE");
  int w = strlen(state) * 6;
  display.setCursor(125 - w, 1);
  display.println(state);
  display.drawFastHLine(3, 9, 122, SSD1306_WHITE);
}

void uiPip(int x, int y, bool filled) {
  if (filled)
    display.fillRect(x, y, 4, 4, SSD1306_WHITE);
  else
    display.drawRect(x, y, 4, 4, SSD1306_WHITE);
}

void drawIdleAnimation() {
  unsigned long now = millis();
  bool frame = ((now / 700) % 2) == 0;

  display.clearDisplay();
  uiTinyHeader("IDLE");
  drawCompanion(52, 17, 0, frame);

  if (((now / 500) % 2) == 0)
    display.fillRect(37, 22, 2, 2, SSD1306_WHITE);
  if (((now / 900) % 2) == 0)
    display.fillRect(90, 27, 2, 2, SSD1306_WHITE);

  uiCenterText("TAKE A MOMENT", 42);
  display.setCursor(4, 57);
  display.println("READY");

  uiPip(106, 56, true);
  uiPip(113, 56, true);
  uiPip(120, 56, true);

  display.display();
}

void drawBreathCircle(int radius, const char* phase) {
  unsigned long elapsed = millis() - phaseStart;

  bool isIn   = strcmp(phase, "BREATHE IN") == 0;
  bool isHold = strcmp(phase, "HOLD") == 0;
  bool isOut  = strcmp(phase, "BREATHE OUT") == 0;

  unsigned long duration =
      isIn ? BREATH_IN_MS :
      isHold ? BREATH_HOLD_MS :
      BREATH_OUT_MS;

  float progress = constrain((float)elapsed / (float)duration, 0.0f, 1.0f);

  display.clearDisplay();
  uiTinyHeader("BREATH");

  int baseX = 52;
  int widthShift;

  if (isIn)
    widthShift = (int)(progress * 5.0f);
  else if (isHold)
    widthShift = 5;
  else
    widthShift = 5 - (int)(progress * 5.0f);

  int x = baseX - widthShift;
  int mood = isIn ? 2 : (isHold ? 3 : 4);

  drawCompanion(x, 15, mood, ((millis() / 500) % 2) == 0);

  int left = 19;
  int right = 109;
  display.drawFastHLine(left, 39, right - left, SSD1306_WHITE);

  int marker;
  if (isIn)
    marker = left + (int)((right - left) * progress);
  else if (isHold)
    marker = right;
  else
    marker = right - (int)((right - left) * progress);

  display.fillRect(marker - 2, 37, 5, 5, SSD1306_WHITE);

  uiCenterText(isIn ? "IN" : (isHold ? "HOLD" : "OUT"), 45);

  display.setCursor(4, 57);
  display.print("CYCLE ");
  display.print(breathCycle + 1);
  display.print("/");
  display.print(BREATH_CYCLES);

  uiPip(106, 56, isIn);
  uiPip(113, 56, isHold);
  uiPip(120, 56, isOut);

  display.display();
}

void drawAnalyzing() {
  unsigned long now = millis();
  bool frame = ((now / 500) % 2) == 0;

  display.clearDisplay();
  uiTinyHeader("THINKING");
  drawCompanion(52, 17, 5, frame); // mood 5 = listening/thoughtful

  uiCenterText("LOOKING BACK ON", 42);
  uiCenterText("YOUR SESSION...", 51);

  // simple pulsing dots so it doesn't look frozen
  int dotCount = ((now / 400) % 4);
  char dots[5] = "";
  for (int i = 0; i < dotCount; i++) dots[i] = '.';
  dots[dotCount] = '\0';
  display.setCursor(4, 57);
  display.print(dots);

  display.display();
}

void updateGrounding() {
  unsigned long elapsed = millis() - phaseStart;
  unsigned long now = millis();

  if (promptPhase == 0 && elapsed == 0)
    setLED(150, 60, 200);

  display.clearDisplay();

  int item = (int)(elapsed / (GROUND_PHASE_MS / 3));
  item = constrain(item, 0, 2);

  const char* state =
      promptPhase == 0 ? "SEE" :
      promptPhase == 1 ? "HEAR" : "TOUCH";

  uiTinyHeader(state);

  if (promptPhase == 0) {
    int mood = item == 0 ? 7 : (item == 1 ? 8 : 0);
    drawCompanion(52, 14, mood, ((now / 500) % 2) == 0);

    if (item == 0) {
      display.drawFastHLine(31, 25, 8, SSD1306_WHITE);
      display.drawPixel(31, 24, SSD1306_WHITE);
      display.drawPixel(31, 26, SSD1306_WHITE);
    }
    else if (item == 1) {
      display.drawFastHLine(89, 25, 8, SSD1306_WHITE);
      display.drawPixel(96, 24, SSD1306_WHITE);
      display.drawPixel(96, 26, SSD1306_WHITE);
    }
    else {
      display.drawRect(62, 12, 5, 5, SSD1306_WHITE);
    }

    uiCenterText("FIND 3 THINGS YOU SEE", 40);
  }
  else if (promptPhase == 1) {
    int mood = item == 0 ? 11 : (item == 1 ? 12 : 5);
    drawCompanion(52, 14, mood, ((now / 650) % 2) == 0);

    if (item == 0) {
      display.drawFastHLine(30, 23, 8, SSD1306_WHITE);
      display.drawFastHLine(33, 27, 5, SSD1306_WHITE);
    }
    else if (item == 1) {
      display.drawFastHLine(90, 23, 8, SSD1306_WHITE);
      display.drawFastHLine(90, 27, 5, SSD1306_WHITE);
    }
    else {
      display.drawCircle(64, 27, 5, SSD1306_WHITE);
      display.drawCircle(64, 27, 2, SSD1306_WHITE);
    }

    uiCenterText("NOTICE 3 SOUNDS", 40);
  }
  else {
    int mood = 9;
    drawCompanion(52, 13, mood, ((now / 650) % 2) == 0);

    if (item == 0) {
      display.drawRect(28, 23, 12, 8, SSD1306_WHITE);
      display.drawFastHLine(30, 25, 8, SSD1306_WHITE);
      display.drawFastHLine(30, 28, 8, SSD1306_WHITE);
    }
    else if (item == 1) {
      display.drawFastHLine(87, 29, 13, SSD1306_WHITE);
      display.drawFastVLine(87, 22, 7, SSD1306_WHITE);
      display.drawLine(87, 22, 94, 22, SSD1306_WHITE);
    }
    else {
      display.drawLine(51, 28, 59, 23, SSD1306_WHITE);
      display.drawLine(77, 28, 69, 23, SSD1306_WHITE);
      display.fillCircle(64, 21, 2, SSD1306_WHITE);
    }

    uiCenterText("NOTICE 3 THINGS YOU FEEL", 40);
  }

  display.setCursor(4, 55);
  display.print(item + 1);
  display.print("/3");

  display.drawFastHLine(22, 58, 78, SSD1306_WHITE);

  for (int i = 0; i < 3; i++) {
    int x = 48 + i * 11;
    if (i < item + 1)
      display.fillRect(x, 56, 7, 5, SSD1306_WHITE);
    else
      display.drawRect(x, 56, 7, 5, SSD1306_WHITE);
  }

  display.display();

  if (elapsed >= GROUND_PHASE_MS) {
    promptPhase++;
    phaseStart = millis();

    if (promptPhase >= 3) {
      currentPrompt = NONE;
      Serial.write(SYNC, 2);
      Serial.write(']');
    }
  }
}

void updateSimpleMessage(const char* line1, const char* line2, int r, int g, int b) {
  unsigned long elapsed = millis() - phaseStart;
  unsigned long now = millis();

  if (elapsed == 0)
    setLED(r, g, b);

  display.clearDisplay();

  bool done = line1 && strcmp(line1, "Well done!") == 0;
  uiTinyHeader(done ? "DONE" : "CHECK-IN");

  drawCompanion(52, 14, done ? 6 : 10, ((now / 700) % 2) == 0);

  uiCenterText(line1, 39);
  uiCenterText(line2, 48);

  float p = constrain((float)elapsed / (float)SIMPLE_MSG_MS, 0.0f, 1.0f);
  display.drawFastHLine(24, 59, 80, SSD1306_WHITE);
  int marker = 24 + (int)(80 * p);
  display.fillRect(marker - 2, 57, 5, 5, SSD1306_WHITE);

  display.display();

  if (elapsed >= SIMPLE_MSG_MS) {
    currentPrompt = NONE;
    Serial.write(SYNC, 2);
    Serial.write(']');
  }
}

// -------------------------------------------------------------------------
// STRESS CONTEXT — non-blocking. Called every loop while promptPhase == -1;
// simply redraws the same screen each time until CONTEXT_MS elapses.
// -------------------------------------------------------------------------

void drawStressContext() {
  if (strlen(stressContext) == 0) return;

  display.clearDisplay();
  uiTinyHeader("LISTENING");

  drawCompanion(52, 10, 5, ((millis() / 700) % 2) == 0);

  display.setCursor(4, 35);
  display.println("I NOTICED:");

  int len = strlen(stressContext);

  if (len <= 19) {
    display.setCursor(4, 44);
    display.println(stressContext);
  } else {
    char line1[20];
    char line2[5];

    memset(line1, 0, sizeof(line1));
    memset(line2, 0, sizeof(line2));

    strncpy(line1, stressContext, 19);
    strncpy(line2, stressContext + 19, 4);

    display.setCursor(4, 42);
    display.println(line1);

    display.setCursor(4, 51);
    display.println(line2);
  }

  display.setCursor(4, 60);
  display.println("I'M HERE.");

  display.display();
}

// -------------------------------------------------------------------------
// CUSTOM MESSAGE — paginated personalized insight from relationship_llm.py
// Same visual language as the rest of the UI: tiny header, bobbing
// companion, centered text, progress bar footer. Auto-advances through
// pages, then closes itself like the other prompts.
// -------------------------------------------------------------------------

// Greedy word-wrap into MSG_LINE_LEN-1 char lines, breaking on spaces
// where possible so words aren't split mid-word.
void wrapCustomMessage() {
  msgLineCount = 0;
  int len = strlen(customMessage);
  int start = 0;
  const int maxCharsPerLine = MSG_LINE_LEN - 1;

  while (start < len && msgLineCount < MSG_MAX_LINES) {
    int end = start + maxCharsPerLine;
    if (end >= len) {
      end = len;
    } else {
      int breakAt = end;
      while (breakAt > start && customMessage[breakAt] != ' ') breakAt--;
      if (breakAt > start) end = breakAt;
    }
    int lineLen = end - start;
    if (lineLen >= MSG_LINE_LEN) lineLen = MSG_LINE_LEN - 1;

    strncpy(msgLines[msgLineCount], customMessage + start, lineLen);
    msgLines[msgLineCount][lineLen] = '\0';
    msgLineCount++;

    start = end;
    while (start < len && customMessage[start] == ' ') start++;
  }
}

void drawCustomMessage(int page, int totalPages) {
  display.clearDisplay();
  uiTinyHeader("FOR YOU");

  bool frame = ((millis() / 700) % 2) == 0;
  drawCompanion(52, 11, 10, frame);  // mood 10 = encouraging

  int startLine = page * MSG_LINES_PER_PAGE;
  int y = 33;
  for (int i = 0; i < MSG_LINES_PER_PAGE; i++) {
    int idx = startLine + i;
    if (idx >= msgLineCount) break;
    uiCenterText(msgLines[idx], y);
    y += 9;
  }
  display.display();
}

void updateCustomMessage() {
  unsigned long elapsed = millis() - phaseStart;

  int totalPages = (msgLineCount + MSG_LINES_PER_PAGE - 1) / MSG_LINES_PER_PAGE;
  if (totalPages < 1) totalPages = 1;

  int page = promptPhase;
  if (page >= totalPages) page = totalPages - 1;

  // Slow warm amber breathing glow — deliberately distinct from the
  // breathing (red/pink/blue) and grounding (purple) colors so this
  // reads as "a note for you," not an exercise prompt.
  unsigned long cyclePos = millis() % 3000;
  float t = cyclePos / 3000.0f;
  float wave = (t < 0.5f) ? (t * 2.0f) : (2.0f - t * 2.0f);  // triangle 0->1->0
  int glow = 30 + (int)(wave * 170);
  setLED(glow, (int)(glow * 0.55f), 0);

  drawCustomMessage(page, totalPages);

  if (elapsed >= MSG_PAGE_MS) {
    promptPhase++;
    phaseStart = millis();
    if (promptPhase >= totalPages) {
      currentPrompt = NONE;
      Serial.write(SYNC, 2);
      Serial.write(']');
    }
  }
}

void updatePrompts() {
  switch (currentPrompt) {
    case BREATHING:     updateBreathing(); break;
    case GROUNDING:     updateGrounding(); break;
    case CHECKIN:
      updateSimpleMessage("Checking in", "How are you?", 255, 255, 0);
      break;
    case ENCOURAGEMENT:
      updateSimpleMessage("Well done!", "Keep it up!", 0, 255, 0);
      break;
    case MESSAGE:        updateCustomMessage(); break;
    case NONE:
      setLED(0, 0, 40);
      drawIdleAnimation();
      // if a message was waiting for the previous intervention to finish, show it now
      if (pendingMessage) {
        pendingMessage = false;
        startPrompt(MESSAGE);
      }
      break;
  }
}

// =========================================================================
// 4. COMMAND HANDLER
// =========================================================================
void handleCommand(char cmd) {
  switch (cmd) {

    case 'B':
      if (currentPrompt != BREATHING) {
        startPrompt(BREATHING);
      }
      break;

    case 'G':
      if (currentPrompt != GROUNDING) {
        startPrompt(GROUNDING);
      }
      break;

    case 'C':
      if (currentPrompt != CHECKIN) {
        startPrompt(CHECKIN);
      }
      break;

    case 'E':
      if (currentPrompt != ENCOURAGEMENT) {
        startPrompt(ENCOURAGEMENT);
      }
      break;

    case 'N':
      currentPrompt = NONE;
      break;

    case 'T': {
      // receive personalised stress context from Python
      // format: 'T' + 1 length byte + N topic bytes (max 23 chars)
      unsigned long waitStart = millis();
      while (Serial.available() < 1 && millis() - waitStart < 500);
      if (Serial.available() > 0) {
        int len = Serial.read();
        len = min(len, 23);
        waitStart = millis();
        while (Serial.available() < len && millis() - waitStart < 500);
        int bytesRead = Serial.readBytes(stressContext, len);
        stressContext[bytesRead] = '\0';
      }
      break;
    }

    case 'M': {
      unsigned long waitStart = millis();
      while (Serial.available() < 2 && millis() - waitStart < 500);
      if (Serial.available() >= 2) {
        uint8_t lenBytes[2];
        Serial.readBytes(lenBytes, 2);
        int len = lenBytes[0] | (lenBytes[1] << 8);
        len = min(len, CUSTOM_MSG_MAXLEN);

        waitStart = millis();
        while (Serial.available() < len && millis() - waitStart < 1000);
        int bytesRead = Serial.readBytes(customMessage, len);
        customMessage[bytesRead] = '\0';

        wrapCustomMessage();
        analyzing = false;   // add this line
        if (currentPrompt == NONE) {
          // device is idle — show it immediately
          startPrompt(MESSAGE);
        } else {
          // an intervention is running — wait for it to finish naturally
          pendingMessage = true;
        }
      }
      break;
    }

    case 'S': {
      analyzing = true;
      analyzeStart = millis();
      currentPrompt = NONE; // clear any lingering prompt state
      break;
    }
  }
}

// =========================================================================
// 5. SETUP
// =========================================================================
void setup() {
  Serial.begin(921600);

  I2Cone.begin(SDA1, SCL1, 100000);
  I2Ctwo.begin(SDA2, SCL2, 400000);

  // OLED
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("ERROR: SSD1306 not found");
    while (1);
  }
  display.clearDisplay();
  display.display();
  showStartupAnimation();

  // MLX90614
  if (!mlx.begin(0x5A, &I2Cone)) {
    Serial.println("ERROR: MLX90614 not found");
    while (1);
  }

  // MAX30102
  if (!monitor.begin(I2Ctwo, I2C_SPEED_FAST)) {
    Serial.println("ERROR: MAX30102 not found");
    while (1);
  }
  monitor.setup();

  // MPU9250
  mpu.setWire(&I2Ctwo);
  mpu.beginAccel();

  // I2S microphone
  i2s_config_t i2s_config = {
    .mode                 = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate          = AUDIO_SAMPLE_RATE,
    .bits_per_sample      = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format       = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = (i2s_comm_format_t)I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags     = 0,
    .dma_buf_count        = 2,
    .dma_buf_len          = 256,
    .use_apll             = false
  };
  i2s_pin_config_t pin_config = {
    .bck_io_num   = I2S_SCK,
    .ws_io_num    = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num  = I2S_SD
  };
  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_zero_dma_buffer(I2S_PORT);

  // RGB LED
  pinMode(LED_R, OUTPUT);
  pinMode(LED_G, OUTPUT);
  pinMode(LED_B, OUTPUT);
  setLED(0, 0, 0);

  display.clearDisplay();
  display.display();

  Serial.println("READY");
}

// =========================================================================
// 6. MAIN LOOP
// =========================================================================
void sendPhysioPacket() {
  float objTemp = mlx.readObjectTempC();
  long  irValue = monitor.getIR();
  float irF     = (float)irValue;

  float accX = 0.0, accY = 0.0, accZ = 0.0;
  if (mpu.accelUpdate() == 0) {
    accX = mpu.accelX();
    accY = mpu.accelY();
    accZ = mpu.accelZ();
  }

  uint32_t ts = millis();

  Serial.write(SYNC, 2);
  Serial.write('P');
  Serial.write((uint8_t*)&ts,      4);
  Serial.write((uint8_t*)&objTemp, 4);
  Serial.write((uint8_t*)&irF,     4);
  Serial.write((uint8_t*)&accX,    4);
  Serial.write((uint8_t*)&accY,    4);
  Serial.write((uint8_t*)&accZ,    4);
}

void sendAudioChunk() {
  size_t bytesRead = 0;
  i2s_read(I2S_PORT, i2sReadBuf, sizeof(i2sReadBuf), &bytesRead, portMAX_DELAY);
  int samplesRead = bytesRead / sizeof(int32_t);

  for (int i = 0; i < samplesRead; i++) {
    audioSendBuf[i] = (int16_t)(i2sReadBuf[i] >> 14);
  }

  uint16_t lenBytes = samplesRead * sizeof(int16_t);
  Serial.write(SYNC, 2);
  Serial.write('A');
  Serial.write((uint8_t*)&lenBytes, 2);
  Serial.write((uint8_t*)audioSendBuf, lenBytes);
}

void loop() {
  if (!analyzing) {
    sendAudioChunk();

    if (millis() - lastPhysioSample >= physioIntervalMs) {
      lastPhysioSample = millis();
      sendPhysioPacket();
    }
  } else {
    // safety fallback — if no 'M' ever arrives, don't stay stuck forever
    if (millis() - analyzeStart > ANALYZE_TIMEOUT_MS) {
      analyzing = false;
    }
  }

  if (Serial.available() > 0) {
    char cmd = Serial.read();
    handleCommand(cmd);
  }

  if (analyzing) {
    drawAnalyzing();
  } else {
    updatePrompts();
  }
}