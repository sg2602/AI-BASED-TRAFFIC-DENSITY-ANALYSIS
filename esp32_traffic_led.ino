/*
  ESP32 Traffic Light Controller
  Commands over serial (newline terminated):
  - RED
  - YELLOW
  - GREEN:<seconds>
*/

const int RED_PIN = 23;
const int YELLOW_PIN = 22;
const int GREEN_PIN = 21;

String inputLine = "";

void setRed() {
  digitalWrite(RED_PIN, HIGH);
  digitalWrite(YELLOW_PIN, LOW);
  digitalWrite(GREEN_PIN, LOW);
}

void setYellow() {
  digitalWrite(RED_PIN, LOW);
  digitalWrite(YELLOW_PIN, HIGH);
  digitalWrite(GREEN_PIN, LOW);
}

void setGreen() {
  digitalWrite(RED_PIN, LOW);
  digitalWrite(YELLOW_PIN, LOW);
  digitalWrite(GREEN_PIN, HIGH);
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "RED") {
    setRed();
    Serial.println("ACK:RED");
    return;
  }

  if (cmd == "YELLOW") {
    setYellow();
    Serial.println("ACK:YELLOW");
    return;
  }

  if (cmd.startsWith("GREEN")) {
    setGreen();
    Serial.println("ACK:GREEN");
    return;
  }

  Serial.print("ERR:UNKNOWN_CMD:");
  Serial.println(cmd);
}

void setup() {
  pinMode(RED_PIN, OUTPUT);
  pinMode(YELLOW_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);

  setRed();
  Serial.begin(115200);
  Serial.println("ESP32 traffic light ready");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleCommand(inputLine);
      inputLine = "";
    } else if (c != '\r') {
      inputLine += c;
    }
  }
}
