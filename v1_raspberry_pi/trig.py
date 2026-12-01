import RPi.GPIO as GPIO
import time
GPIO.cleanup()
# Set up GPIO mode
def trig():
   
    GPIO.setmode(GPIO.BCM)

    # Set the GPIO pin for the servo (e.g., GPIO17)
    servo_pin = 27

    # Set up the servo pin as an output
    GPIO.setup(servo_pin, GPIO.OUT)

    # Set the PWM (Pulse Width Modulation) frequency (50Hz for servos)
    pwm = GPIO.PWM(servo_pin, 50)

    # Start PWM with a 0% duty cycle
    pwm.start(0)

    # Function to move the servo to a specific angle
    def move_servo(angle):
        # Map the angle (0-180) to the corresponding pulse width
        duty_cycle = (angle / 18) + 2
        pwm.ChangeDutyCycle(duty_cycle)
        time.sleep(1)  # Wait for the servo to reach the posi

    try:

            # Move the servo to 0 degrees
        move_servo(10)
        time.sleep(1)  # Wait for 2 seconds

            # Move the servo to 180 degrees
        move_servo(100)
        time.sleep(1)  # Wait for 2 seconds
       
        move_servo(90)
        time.sleep(1)
       
        move_servo(45)
        time.sleep(1)
       
        move_servo(10)
        time.sleep(1)

            # Repeat the loop

    except KeyboardInterrupt:
        print("Program stopped")

    finally:
        pwm.stop()  # Stop PWM
        GPIO.cleanup()  # Clean up GPIO
trig()

