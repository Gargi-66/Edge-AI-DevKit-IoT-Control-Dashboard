import network
import socket
import time
from machine import Pin, PWM

# WIFI
ssid = "Mahesh's A55"
password = "binka1865"

wifi = network.WLAN(network.STA_IF)
wifi.active(True)
wifi.connect(ssid, password)

print("Connecting to WiFi...")

while not wifi.isconnected():
    time.sleep(1)

print("Connected to WiFi")
print("IP:", wifi.ifconfig()[0])

# ==========================================
# 1. HARDWARE PINS CONFIGURATION
# ==========================================
led0 = Pin(0, Pin.OUT)
led1 = Pin(1, Pin.OUT)
led2 = Pin(2, Pin.OUT)

# BUZZER
buzzer = PWM(Pin(17))
buzzer.freq(2000)

# SERVER
SERVER_IP = "10.178.78.85"  # your laptop IP
PORT = 5000

s = socket.socket()
s.connect((SERVER_IP, PORT))

s.send("BOARD\n".encode())

print("Connected to server")

# Non-blocking buzzer logic
buzz_timer = None

def stop_buzz(t):
    buzzer.duty_u16(0)

def buzz():
    global buzz_timer
    buzzer.duty_u16(40000)
    # Use timer instead of time.sleep(1) to avoid blocking the socket
    from machine import Timer
    if buzz_timer:
        buzz_timer.deinit()
    buzz_timer = Timer(-1)
    buzz_timer.init(period=1000, mode=Timer.ONE_SHOT, callback=stop_buzz)

def led_alert():
    led0.value(1)
    led1.value(1)
    led2.value(1)

buffer = ""
while True:
    try:
        data = s.recv(1024)
        if not data:
            continue
            
        buffer += data.decode()
        
        while '\n' in buffer:
            msg, buffer = buffer.split('\n', 1)
            msg = msg.strip()
            
            if not msg:
                continue

            print("Command:", msg)

            if msg == "BUZZ":
                led_alert()
                buzz()

            elif msg == "ALERT":
                led_alert()
                buzz()
                
    except Exception as e:
        print("Error:", e)
        time.sleep(1)
