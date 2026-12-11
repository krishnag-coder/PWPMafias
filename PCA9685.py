# Driver for the PCA9685 chip on the motor driver HAT
#
# The PCA9685 makes 16 PWM signals. On the motor HAT those signals go into the
# motor driver chip: one PWM channel sets each motor's speed, and two channels
# set its direction. motors.py uses only the three methods it needs:
#   setPWMFreq(freq)              -> sets how fast the PWM signal repeats
#   setDutycycle(channel, 0-100)  -> sets a motor's speed in percent
#   setLevel(channel, 0 or 1)     -> sets a direction pin fully off or fully on

import time

# smbus2 can be installed with pip; the older smbus comes with Raspberry Pi OS
try:
    from smbus2 import SMBus
except ImportError:
    from smbus import SMBus


class PCA9685:
    # Register addresses inside the chip (from the PCA9685 datasheet)
    MODE1 = 0x00
    MODE2 = 0x01
    PRESCALE = 0xFE
    LED0_ON_L = 0x06

    # Bits in the MODE1 register
    RESTART = 0x80
    SLEEP = 0x10
    ALLCALL = 0x01

    # Bit in the ON_H/OFF_H registers that makes a channel fully on or fully off
    FULL = 0x10

    # Oscillator inside the chip runs at 25 MHz
    OSC_HZ = 25_000_000

    def __init__(self, address=0x40, debug=False, bus=1):
        self.address = address
        self.debug = debug
        # I2C bus 1 is the one on the Pi's GPIO pins
        self.bus = SMBus(bus)
        # Turn every output off, then wake the chip up (it starts asleep)
        self.all_off()
        self.write(self.MODE2, 0x04)          # normal push-pull outputs
        self.write(self.MODE1, self.ALLCALL)  # awake
        time.sleep(0.005)                     # oscillator needs 0.5 ms to start

    # Writes one byte to a register in the chip
    def write(self, reg, value):
        self.bus.write_byte_data(self.address, reg, value & 0xFF)
        if self.debug:
           print(f"I2C write 0x{reg:02X} = 0x{value & 0xFF:02X}")

    # Reads one byte from a register in the chip
    def read(self, reg):
        return self.bus.read_byte_data(self.address, reg)

    # Sets the PWM frequency for all channels (the chip must sleep while it changes)
    def setPWMFreq(self, freq):
        prescale = int(round(self.OSC_HZ / (4096.0 * freq))) - 1
        prescale = max(3, min(255, prescale))
        old = self.read(self.MODE1)
        self.write(self.MODE1, (old & ~self.RESTART) | self.SLEEP)
        self.write(self.PRESCALE, prescale)
        self.write(self.MODE1, old & ~self.SLEEP)
        time.sleep(0.005)
        self.write(self.MODE1, (old & ~self.SLEEP) | self.RESTART)
        if self.debug:
            print(f"PWM frequency {freq} Hz (prescale {prescale})")

    # Sets one channel's raw on/off times (0-4095 out of each PWM cycle)
    def setPWM(self, channel, on, off):
        base = self.LED0_ON_L + 4 * channel
        self.write(base, on & 0xFF)
        self.write(base + 1, on >> 8)
        self.write(base + 2, off & 0xFF)
             self.write(base + 3, off >> 8)

    # Sets a channel fully on (value 1) or fully off (value 0)
    def setLevel(self, channel, value):
        base = self.LED0_ON_L + 4 * channel
        if value:
            self.write(base, 0)
            self.write(base + 1, self.FULL)
            self.write(base + 2, 0)
            self.write(base + 3, 0)
        else:
            self.write(base, 0)
            self.write(base + 1, 0)
            self.write(base + 2, 0)
            self.write(base + 3, self.FULL)

    # Sets a channel's duty cycle in percent: 0 = stopped, 100 = full speed
    def setDutycycle(self, channel, pulse):
        pulse = max(0, min(100, pulse))
        if pulse == 0:
            self.setLevel(channel, 0)
        elif pulse == 100:
            self.setLevel(channel, 1)
        else:
            self.setPWM(channel, 0, int(pulse * 4095 / 100))
              # Turns all 16 channels fully off
    def all_off(self):
        for channel in range(16):
            self.setLevel(channel, 0)

