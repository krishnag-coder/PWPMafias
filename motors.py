
# Drives the two motors through the PCA9685 board

# Imports time for the short pauses the motor driver chip needs
import time

# Imports threading so only one command talks to the motor chip at a time
import threading

# Imports the I2C library used to talk to the motor driver chip
try:
    import smbus
except ImportError:
    try:
        import smbus2 as smbus
    except ImportError:
        smbus = None

from robot_config import MOTOR_TRIM, MOTOR_I2C_BUS, MOTOR_I2C_ADDRESS, MOTOR_PWM_FREQ, MOTOR_MIN_POWER


# Talks to the PCA9685 motor driver chip directly over I2C.
# Uses the same steps as the motor test that worked: wake the chip by writing 0x00 to MODE1,
# then set each channel with its four ON/OFF registers (0x10 in the high byte = fully on or off).
class PCA9685:
    MODE1 = 0x00
    PRESCALE = 0xFE
    LED0_ON_L = 0x06

    def __init__(self, address=MOTOR_I2C_ADDRESS, bus=MOTOR_I2C_BUS, debug=False):
        if smbus is None:
            raise ImportError("smbus is not installed: run  sudo apt install python3-smbus  "
                              "or  pip install smbus2  inside the virtual environment")
        self.address = address
        self.bus = smbus.SMBus(bus)
        self.wake()

    # Wakes the chip up (clears its sleep bit), exactly like the working motor test
    def wake(self):
        self.bus.write_byte_data(self.address, self.MODE1, 0x00)
        time.sleep(0.01)

    # Reads the MODE1 register (useful to check the chip is answering)
    def mode1(self):
        return self.bus.read_byte_data(self.address, self.MODE1)

    # Sets the PWM frequency: the chip must be asleep while the frequency is changed
    def setPWMFreq(self, freq):
        prescale = int(round(25000000.0 / (4096.0 * freq)) - 1)
        prescale = max(3, min(255, prescale))
        self.bus.write_byte_data(self.address, self.MODE1, 0x10)   # sleep
        self.bus.write_byte_data(self.address, self.PRESCALE, prescale)
        self.wake()                                                  # wake up again
        self.bus.write_byte_data(self.address, self.MODE1, 0x80)   # restart the PWM outputs
        time.sleep(0.005)

    # Writes the four ON/OFF registers of one channel, one byte at a time
    def _write_channel(self, channel, values):
        base = self.LED0_ON_L + 4 * channel
        for i, v in enumerate(values):
            self.bus.write_byte_data(self.address, base + i, v)

    # Turns a channel fully on (value 1) or fully off (value 0): used for the direction pins
    def setLevel(self, channel, value):
        self._write_channel(channel, [0, 0x10, 0, 0] if value else [0, 0, 0, 0x10])

    # Sets a channel's power from 0 to 100 percent: used for the motor speed pins
    def setDutycycle(self, channel, pulse):
        pulse = max(0, min(100, int(round(pulse))))
        if pulse >= 100:
            self._write_channel(channel, [0, 0x10, 0, 0])        # fully on
        elif pulse <= 0:
            self._write_channel(channel, [0, 0, 0, 0x10])        # fully off
        else:
            off = int(pulse * 4095 / 100)
            self._write_channel(channel, [0, 0, off & 0xFF, off >> 8])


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
        self.pwm = PCA9685(MOTOR_I2C_ADDRESS, debug=False)
        self.pwm.setPWMFreq(MOTOR_PWM_FREQ)
        self.powered_on = False
        self.trim = dict(MOTOR_TRIM)
        self.motion = None
        self.lock = threading.Lock()

        # Make sure both motors start stopped
        self.stop_motors()
        print("Motor driver ready: MODE1 =", hex(self.pwm.mode1()))

    # Helper function clamping motor speed values between 0 and 100
    @staticmethod
    def _clamp(v):
        return int(max(0, min(100, round(v))))

    # Turns a requested speed into motor power: any movement gets at least MOTOR_MIN_POWER
    @staticmethod
    def _power(speed):
        if speed <= 0:
            return 0
        return MOTOR_MIN_POWER + speed * (100 - MOTOR_MIN_POWER) / 100.0

    # Sends low-level PWM duty cycles and direction levels to both motors
    def _drive(self, speed_a, speed_b, a_forward, b_forward):
        # Any movement gets at least MOTOR_MIN_POWER so the wheels actually turn
        speed_a, speed_b = self._power(speed_a), self._power(speed_b)

        # Set the direction pins first, then the speed, so a motor never runs the wrong way for a moment
        self.pwm.setLevel(self.AIN1, 0 if a_forward else 1)
        self.pwm.setLevel(self.AIN2, 1 if a_forward else 0)
        self.pwm.setLevel(self.BIN1, 0 if b_forward else 1)
        self.pwm.setLevel(self.BIN2, 1 if b_forward else 0)

        # Set motor A and motor B speed (PWM duty cycle)
        self.pwm.setDutycycle(self.PWMA, self._clamp(speed_a))
        self.pwm.setDutycycle(self.PWMB, self._clamp(speed_b))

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
        with self.lock:
            return self._set_trim(forward, backward)

    # Changes the trim values (called by set_trim)
    def _set_trim(self, forward=None, backward=None):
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
        # Only one command at a time talks to the motor chip. If the chip does not answer
        # (loose wire, chip asleep), wake it up and try once more before reporting an error.
        with self.lock:
            for attempt in (1, 2):
                try:
                    return self._execute(command, payload)
                except OSError as exc:
                    print("Motor driver I2C error:", exc, "(attempt %d)" % attempt)
                    try:
                        self.pwm.wake()
                        self.pwm.setPWMFreq(MOTOR_PWM_FREQ)
                    except OSError:
                        pass
            return {"status": "error",
                    "reason": "Motor driver not responding on I2C. Check the HAT and wiring."}, 500

    # Carries out one command (called by execute)
    def _execute(self, command, payload=None):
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
