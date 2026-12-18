from gpiozero import OutputDevice
from time import sleep

relay = OutputDevice(17, active_high=True, initial_value=False)

try:
    while True:
        print("벨트 ON")
        relay.on()
        sleep(3)
        print("벨트 OFF")
        relay.off()
        sleep(2)
except KeyboardInterrupt:
    relay.off()
    print("정지")