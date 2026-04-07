import serial
import time

# Set this to your ESP32 port
try:
    esp32 = serial.Serial(port='COM5', baudrate=115200, timeout=.1)
    print("Successfully connected to the Traffic Controller!")
except:
    print("Connection failed. Make sure Arduino Serial Monitor is CLOSED.")
    exit()

while True:
    cmd = input("Type 'G' to trigger Green Light (or 'Q' to quit): ").upper()
    
    if cmd == 'G':
        esp32.write(bytes('H', 'utf-8'))
        print("Signal Sent: Turning Green!")
    elif cmd == 'Q':
        break

esp32.close()