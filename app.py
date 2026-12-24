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

# LFM Routing model setup + warmup + functions
model_id = "LiquidAI/LFM2.5-Encoder-350M-Prompt-Router"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
routingmodel = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
routingmodel = routingmodel.to("mps")

def warmup():
    startuproutes = ["Bedside Light On", "Bedside Light Off", "Desk Light Off", "Desk Light On", "Bedroom Light On", "Bedroom Light Off"]
    startprompt = "warmup"
    data = routingmodel.route(startprompt, startuproutes, tokenizer=tokenizer)
    top = max(data, key=lambda x: x["score"])
    
    seg, _ = model.transcribe(np.zeros(16000, dtype=np.float32))
    warm = " ".join(s.text for s in seg).strip()


def best_device(userinput, device_routes):
    data = routingmodel.route(userinput, device_routes, tokenizer=tokenizer)
    top = max(data, key=lambda x: x["score"])
    return top["route"], top["score"]

def on_off(userinput: str):
    global on_routing_time
    routes = ["Turn device on", "Turn device off"]
    
    on_routing_time = time.perf_counter()
    
    data = routingmodel.route(userinput, routes, tokenizer=tokenizer)        
    top = max(data, key=lambda x: x["score"])
    
    on_routing_time = time.perf_counter() - on_routing_time
    
    if top["route"] == routes[0]:
        return True
    else:
        return False
 
def homey_decision(user, devices):
    global dev_routing_time
    
    if not user or not devices:
        return False

    dev_routing_time = time.perf_counter()
    
    device, score = best_device(user, list(devices))
    
    dev_routing_time = time.perf_counter() - dev_routing_time
    
    if score < 0.80:
        return False

    return onoffcontrol(device, on_off(user), devices)
    

""" Fixes
 1. VAD (voice activity/inactivity detection):
    detects when voice stops and then stops recording so program can process stt
    - webrtcvad
    - Silero VAD
 2. Cheaper on/off:
    Use If/else. Fallback to model
 3. Play a sound on wake (maybe)
 
"""

# Homey Stuff
def get_room_devices(zoneid, bearer):
    getdevices = requests.get("http://192.168.3.30/api/manager/devices/device", headers={"Authorization": f"Bearer {bearer}"}, timeout=2)

    devices = {}

    for device in getdevices.json().values():
        if device['zone'] == zoneid:
            devices[device['name']] = device['id']
            
    return devices
            

def onoffcontrol(devicetocontrol, statetoset, deviceslist):
    global homey_time
    
    homey_time = time.perf_counter()
    
    device_id = deviceslist.get(devicetocontrol)
    
    if not device_id:
        return False
    
    response = requests.put(f"http://192.168.3.30/api/manager/devices/device/{device_id}/capability/onoff", headers={"Authorization": f"Bearer {bearer}"}, json={"value": statetoset}, timeout=2)
    response.raise_for_status()
    
    homey_time = time.perf_counter() - homey_time
    return True



# PyAudio Stuff
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1280
audio = pyaudio.PyAudio()
mic_stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)




#OpenWakeWord Stuff
MODEL_PATH = "Hey_Potato_20260228_130124.onnx"
WAKEWORD_KEY = "Hey_Potato_20260228_130124"

openwakemodel = Model(inference_framework='onnx', wakeword_models=[MODEL_PATH])


# Whisper Stuff
model = faster_whisper.WhisperModel("tiny.en", device="cpu", compute_type="int8")

def main():
    global bearer
    bearer = os.environ["BEARER"]
    zoneid = "4cdb0219-bc77-41e8-8fbd-79acd670f01f"
    warmup()

    devices = get_room_devices(zoneid, bearer)
    

    # Main loop
    while True:
        # Get audio
        audio_chunk = np.frombuffer(mic_stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)

        # Feed to openWakeWord model
        wakeword_time = time.perf_counter()
        prediction = openwakemodel.predict(audio_chunk)

        if prediction[WAKEWORD_KEY] > 0.5: #type: ignore
            wakeword_time = time.perf_counter() - wakeword_time
            recording_time = time.perf_counter()
            openwakemodel.reset()
            print("Wakeword detected!")
            
            command_cup = np.frombuffer(mic_stream.read(RATE * 3, exception_on_overflow=False), dtype=np.int16).astype(np.float32) / 32768.0
            
            recording_time = time.perf_counter() - recording_time

            # Transcription 
            whisper_time = time.perf_counter()
            
            segments, _ = model.transcribe(command_cup, initial_prompt="Bedside light, desk light, bedroom light.", beam_size=1)
            user = " ".join(s.text for s in segments).strip()
            
            whisper_time = time.perf_counter() - whisper_time
            
            
            try:
                # Routing and API request
                homey_decision(user, devices)
                
                # Showing Data
                total_time = wakeword_time + whisper_time + dev_routing_time + on_routing_time + homey_time + recording_time
                print(f"User said: {user}\nWakeword took {wakeword_time}s\nRecording took {recording_time}s\nTranscription (faster_whisper) took {whisper_time}s\nDevice Routing took {dev_routing_time}s\nOn/Off Routing took {on_routing_time}s\nHomey API call took {homey_time}s\nTotal: {total_time}s")        
                            
            except Exception as e:
                print(f"An error occured: {e}")
                continue
           
            
            
            



main()