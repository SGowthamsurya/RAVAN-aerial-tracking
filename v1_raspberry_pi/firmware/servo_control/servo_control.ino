#include <Servo.h>

Servo myServos1;  // Servo 1
Servo myServos2;  
Servo myServoc;  // Servo 2
//Servo trig;

int counter = 0;

void setup() {
  myServos1.attach(9);   // Attach Servo 1 to pin 9
  myServos2.attach(11);
  myServoc.attach(10);  // Attach Servo 2 to pin 10
  //trig.attach(6);
  Serial.begin(115200);
  while (!Serial) {}  
}

void loop() {
//  trig.write(180);
  if (Serial.available() > 0) {
    String message = Serial.readStringUntil('\a');  // Read until the delimiter '\a'

    if (message.startsWith("1")) {  // For Servo 1
      int angle = message.substring(1).toInt();  // Extract angle from the message
      if (angle >= 0 && angle <= 180) {
        myServoc.write(angle);  // Move Servo 1
        message = message + " " + String(counter);
        counter++;
        Serial.println(message);  // Send response for Servo 1
      }
    }

    if (message.startsWith("2")) {  // For Servo 2
      int angle = message.substring(1).toInt();  // Extract angle from the message
      if (angle >= 25 && angle <= 155) {
        myServos1.write(angle);  // Move Servo 2
        message = message + " " + String(counter);
        counter++;
        Serial.println(message);  // Send response for Servo 2
      }
    }

 

      if (message.startsWith("3")) {  // For Servo 2
      int angle = message.substring(1).toInt();  // Extract angle from the message
      if (angle >= 25 && angle <= 155) {
        myServos2.write(angle);  // Move Servo 2
        message = message + " " + String(counter);
        counter++;
        Serial.println(message);  // Send response for Servo 2
      }
    }}}