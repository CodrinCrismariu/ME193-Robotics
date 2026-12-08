#include <ArduinoGraphics.h>
#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

Arduino_LED_Matrix matrix;

bool showInstructorText(String message) {
  if (message.length() == 0 || message.length() > 48) {
    return false;
  }
  matrix.clear();
  matrix.beginText(0, 0, 127, 0, 0);
  matrix.print(message.c_str());
  if (message.length() <= 2) {
    matrix.endText();
  } else {
    matrix.endText(SCROLL_LEFT);
  }
  return true;
}

void setup() {
  matrix.begin();
  matrix.textFont(Font_5x7);
  matrix.textScrollSpeed(45);
  matrix.clear();
  Bridge.begin();
  Bridge.provide("instructor_matrix", showInstructorText);
}

void loop() {}

