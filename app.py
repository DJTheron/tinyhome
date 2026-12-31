import pyaudio
import numpy as np
from openwakeword.model import Model
import requests
import faster_whisper
import os
from transformers import AutoModel, AutoTokenizer
from dotenv import load_dotenv
import time

load_dotenv()

""" Fixes
 1. VAD (voice activity/inactivity detection):
    detects when voice stops and then stops recording so program can process stt
    - webrtcvad
    - Silero VAD
 2. Cheaper on/off:
    Use If/else. Fallback to model
 3. Play a sound on wake (maybe)
 4. Homey Light moods
"""

# dictionary of all the times
times = {}


# PyAudio Stuff
RATE = 16000
CHUNK = 1280
mic_stream = pyaudio.PyAudio().open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK) # this is painful
# Somewhere here maybe the audio stream from esp will go

# OpenWakeWord Stuff
MODEL_PATH = "hey_tiny.onnx" # will be swapped for the custom trained "Hey Tiny" wakeword
WAKEWORD_KEY = MODEL_PATH.removesuffix(".onnx")

openwakemodel = Model(inference_framework='onnx', wakeword_models=[MODEL_PATH]) # not sure which device it will run on?? probably CPU


# Whisper Stuff
whispermodel = faster_whisper.WhisperModel("tiny.en", device="cpu", compute_type="int8")

def transcribe(command_audio):
    segments, _ = whispermodel.transcribe(command_audio, initial_prompt="Bedside light, desk light, bedroom light.", beam_size=1) # will need to make initial prompt change depending on the zone if we go multi-node multi-zone
    return " ".join(s.text for s in segments).strip() # .transcribe() doesnt give u the result so u have to extract it and this part is when the model actually computes


# LFM Routing Stuff
model_id = "LiquidAI/LFM2.5-Encoder-350M-Prompt-Router"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True) #unfortunately we have to trust the code as this model is special and doesnt run on a normal inference engine
routingmodel = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
routingmodel = routingmodel.to("mps")

def best_route(userinput, routes):
    data = routingmodel.route(userinput, routes, tokenizer=tokenizer)
    top = max(data, key=lambda x: x["score"]) # returns the top scored thing, a bit complex and unreadable but this is what u need, probablyt use something similar in LLM next token tables so take note!
    return top["route"], top["score"]

def on_off(userinput):
    # if/else check goes here
    route, score = best_route(userinput, ["Turn device on", "Turn device off"])
    return route == "Turn device on" #only returns true if the device must be turned on


# Homey Stuff
HOMEY_URL = "http://192.168.3.30/api/manager/devices/device"
ZONE_ID = "4cdb0219-bc77-41e8-8fbd-79acd670f01f"
headers = {"Authorization": f"Bearer {os.environ['BEARER']}"} # made here reusable also api key is in .env so it doesnt get published to github :/ also good security practice

def get_room_devices(zoneid):
    getdevices = requests.get(HOMEY_URL, headers=headers, timeout=2) # timeout so program doesnt die if homey doesnt respond
    getdevices.raise_for_status()

    devices = {}

    for device in getdevices.json().values():
        if device['zone'] == zoneid:
            devices[device['name']] = device['id']

    return devices

def onoffcontrol(device_id, statetoset):
    response = requests.put(f"{HOMEY_URL}/{device_id}/capability/onoff", headers=headers, json={"value": statetoset}, timeout=2)
    response.raise_for_status()

def homey_decision(user, devices):
    if not user or not devices:
        return False

    # Which device?
    start = time.perf_counter()
    device, score = best_route(user, list(devices))
    times["Device Routing"] = time.perf_counter() - start

    if score < 0.80:
        return False

    # On or off?
    start = time.perf_counter()
    state = on_off(user)
    times["On/Off Routing"] = time.perf_counter() - start

    # Actually switch it
    start = time.perf_counter()
    onoffcontrol(devices[device], state)
    times["Homey API call"] = time.perf_counter() - start

    return True


# first run of a model is slow so get it over with before the first command
def warmup():
    best_route("warmup", ["Desk Light On", "Desk Light Off"])
    transcribe(np.zeros(RATE, dtype=np.float32))


def show_times():
    for step, seconds in times.items():
        print(f"{step} took {seconds * 1000:.0f}ms")

    print(f"Total: {sum(times.values()) * 1000:.0f}ms\n")


def main():
    warmup()
    devices = get_room_devices(ZONE_ID)
    print("[ Ready ] Models loaded and room devices initialised")

    # Main loop
    while True:
        times.clear()
        audio_chunk = np.frombuffer(mic_stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)
        
        # Feed to openWakeWord model
        start = time.perf_counter()
        prediction = openwakemodel.predict(audio_chunk)
        times["Wakeword"] = time.perf_counter() - start

        if prediction[WAKEWORD_KEY] < 0.5: #type: ignore
            continue # continues onto the code underneath 

        print("[ Log ] Wakeword detected!")
        openwakemodel.reset() # so it doesnt trigger twice

        start = time.perf_counter()
        command_audio = np.frombuffer(mic_stream.read(RATE * 3, exception_on_overflow=False), dtype=np.int16).astype(np.float32) / 32768.0
        times["Recording"] = time.perf_counter() - start

        start = time.perf_counter()
        user = transcribe(command_audio)
        times["Transcription"] = time.perf_counter() - start

        print(f"[ Log ] User said: {user}")

        try:
            if not homey_decision(user, devices):
                print("[ Error ] I didn't understand that")
                
        except Exception as e:
            print(f"[ Error ] An error occured: {e}")

        show_times()


main()