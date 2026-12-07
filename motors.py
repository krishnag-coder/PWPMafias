# Drives the two motors through the PCA9685 board

# Imports the hardware driver class for the PCA9685 PWM motor controller board
from PCA9685 import PCA9685

from robot_config import MOTOR_TRIM


# Class managing motor control signals, power states, and motion commands via PCA9685
class Robot:
    def __init__(self):
        # PCA9685 channel pin mappings for motor drivers A and B
        self.PWMA = 0
        self.AIN1 = 2
        self.AIN2 = 1
        self.PWMB = 5
        self.BIN1 = 3
        self.BIN2 = 4

        # Initializes the PWM driver controller at I2C address 0x40
        self.pwm = PCA9685(0x40, debug=False)
        self.pwm.setPWMFreq(50)
        self.powered_on = False
        self.trim = dict(MOTOR_TRIM)
        self.motion = None

    # Helper function clamping motor speed values between 0 and 100
    @staticmethod
    def _clamp(v):
        return int(max(0, min(100, round(v))))

    # Sends low-level PWM duty cycles and direction levels to both motors
    def _drive(self, speed_a, speed_b, a_forward, b_forward):
        # Set motor A PWM duty cycle and directional GPIO pins
        self.pwm.setDutycycle(self.PWMA, self._clamp(speed_a))
        self.pwm.setLevel(self.AIN1, 0 if a_forward else 1)
        self.pwm.setLevel(self.AIN2, 1 if a_forward else 0)
        
        # Set motor B PWM duty cycle and directional GPIO pins
        self.pwm.setDutycycle(self.PWMB, self._clamp(speed_b))
        self.pwm.setLevel(self.BIN1, 0 if b_forward else 1)
        self.pwm.setLevel(self.BIN2, 1 if b_forward else 0)

    # Immediately halts all motor movement
    def stop_motors(self):
        self.motion = None
        # Zero out duty cycles and reset pins for both motors
        self.pwm.setDutycycle(self.PWMA, 0)
        self.pwm.setLevel(self.AIN1, 0)
        self.pwm.setLevel(self.AIN2, 0)
        self.pwm.setDutycycle(self.PWMB, 0)
        self.pwm.setLevel(self.BIN1, 0)
        self.pwm.setLevel(self.BIN2, 0)

    # Toggles the robot's overall power state on or off
    def toggle_power(self):
        self.powered_on = not self.powered_on
        if not self.powered_on:
            self.stop_motors()
        print(f"-> Robot Power System: {'ON' if self.powered_on else 'OFF'}")
        return self.powered_on

    # Commands the robot to move forward, applying motor trim adjustments
    def move_forward(self, speed=45):
        # Compute speed adjustment from forward drift trim settings
        t = self.trim["forward"] / 2.0
        print(f"Moving Forward at speed {speed} (trim {self.trim['forward']:+})")
        # Drive both motors forward with applied trim differences
        self._drive(speed + t, speed - t, True, True)
        self.motion = ("up", speed)

    # Commands the robot to move backward, applying motor trim adjustments
    def move_backward(self, speed=45):
        # Compute speed adjustment from backward drift trim settings
        t = self.trim["backward"] / 2.0
        print(f"Moving Backward at speed {speed} (trim {self.trim['backward']:+})")
        # Drive both motors backward with applied trim differences
        self._drive(speed + t, speed - t, False, False)
        self.motion = ("down", speed)

    # Commands the robot to turn left or right in place
    def turn(self, direction, speed=45):
        if direction == "right":
            print(f"Turning Right at speed {speed}")
            # Spin motor A forward and motor B backward for right pivot turn
            self._drive(speed, speed, True, False)
        elif direction == "left":
            print(f"Turning Left at speed {speed}")
            # Spin motor A backward and motor B forward for left pivot turn
            self._drive(speed, speed, False, True)
        else:
            raise ValueError("Direction must be 'left' or 'right'")
        self.motion = (direction, speed)

    # Updates forward/backward motor drift trim values live
    def set_trim(self, forward=None, backward=None):
        if forward is not None:
            self.trim["forward"] = float(max(-30, min(30, forward)))
        if backward is not None:
            self.trim["backward"] = float(max(-30, min(30, backward)))
            
        # Re-apply current active motion command immediately with updated trim values
        if self.motion and self.motion[0] == "up":
            self.move_forward(self.motion[1])
        elif self.motion and self.motion[0] == "down":
            self.move_backward(self.motion[1])
        return dict(self.trim)

    # Executes high-level movement and power commands received from API requests
    def execute(self, command, payload=None):
        payload = payload or {}

        # Handle power toggle command
        if command == "play":
            return {
                "status": "executed",
                "robot_powered_on": self.toggle_power()
            }

        # Reject movement commands if robot power system is turned off
        if not self.powered_on and command in ["up", "down", "left", "right"]:
            return {
                "status": "ignored",
                "reason": "Robot system is off. Use 'play' to turn on."
            }, 400

        # Extract movement speed parameter from request payload
        speed = payload.get("speed", 50)

        # Route directional commands to corresponding robot methods
        if command == "up":
            self.move_forward(speed)
        elif command == "down":
            self.move_backward(speed)
        elif command == "left":
            self.turn("left", speed)
        elif command == "right":
            self.turn("right", speed)
        elif command == "pause":
            print("Executing Emergency Stop")
            self.stop_motors()
        else:
            return {
                "status": "error",
                "reason": "Unknown command"
            }, 400

        return {
            "status": "executed",
            "command": command,
            "robot_powered_on": self.powered_on
        }


# Instantiates the global robot controller object
robot = Robot()
