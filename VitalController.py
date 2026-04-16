import difflib
import json 
import os

from scipy.io import wavfile
import vita
import random
import numpy as np

# Configuration
sample_rate = 44100
bpm = 120.0
note_dur = 1.0
render_dur = 3.0
pitch = 36  # MIDI note
velocity = 0.7  # [0.0 to 1.0]

# Training data parameters - focused set for sound modeling
TRAINING_PARAMS = {
    # Oscillators - Core Timbre (4 params)
    'osc_1_level': (0.0, 1.0),           # oscillator 1 volume (NORMALIZED)
    'osc_1_unison_voices': (1.0, 16.0),   # unison texture (1-16 voices)  (DISCRETE)
    'osc_1_on': (0.0, 1.0),           # oscillator 1 enable (0 or 1) (DISCRETE)
    'osc_1_pan': (0.0, 1.0),          # stereo position (-1 left, 0 center, 1 right) (NORMALIZED)
    'osc_1_phase': (0.0, 360.0),        # phase offset for wavetable position  (DISCRETE)
    'osc_1_random_phase': (0.0, 1.0),      # randomize phase  (NORMALIZED) 
    'osc_1_spectral_morph_type'
    'osc_2_spectral_morph_amount': (0.0, 100.0),      # wavetable selection
    'osc_2_level': (0.0, 1.0),           # oscillator 1 volume
    'osc_2_unison_voices': (1.0, 16.0),   # unison texture (1-7 voices)  
    'osc_2_on': (0.0, 1.0),           # oscillator 2 enable (0 or 1)
    'osc_3_spectral_morph_amount': (0.0, 100.0),      # wavetable selection
    'osc_3_level': (0.0, 1.0),           # oscillator 1 volume
    'osc_3_unison_voices': (1.0, 16.0),   # unison texture (1-7 voices) 
    'osc_3_on': (0.0, 1.0),           # oscillator 3 enable (0 or 1)

    # Filters - Tone Shaping (3 params)
    'filter_1_cutoff': (0.0, 1.0),       # normalized cutoff frequency
    'filter_1_resonance': (0.0, 1.0),    # filter peak/character
    'filter_1_on': (0.0, 1.0),           # filter enable (0 or 1)
    
    # Envelopes - Dynamics (4 params)
    'env_1_attack': (0.0, 1.0),          # normalized attack time
    'env_1_decay': (0.0, 1.0),           # normalized decay time
    'env_1_sustain': (0.0, 1.0),         # sustain level
    'env_1_release': (0.0, 1.0),         # normalized release time
    
    # Effects - Depth (2 params)
    'reverb_dry_wet': (0.0, 1.0),        # reverb amount
    'distortion_drive': (0.0, 1.0),      # harmonic content
}

# List of preset files with different wavetables
PRESET_FILES = [
    "preset_with_wavetable_1.vital",
    "preset_with_wavetable_2.vital",
]

def randomize_synth():
    """Set all training parameters to random values."""
    controls = synth.get_controls()
    
    params_set = {}
    for param_name, (min_val, max_val) in TRAINING_PARAMS.items():
        if param_name in controls:
            
            random_value = random.uniform(min_val, max_val)
            controls[param_name].set_normalized(random_value)
            params_set[param_name] = random_value
        else:
            print(f"Warning: Parameter '{param_name}' not found in controls")
    
    return params_set

def load_random_preset():
    if PRESET_FILES:
        preset_path = random.choice(PRESET_FILES)
        try:
            synth.load_preset(preset_path)
            print(f"Loaded preset: {preset_path}")
        except Exception as e:
            print(f"Failed to load preset {preset_path}: {e}")
            # Fallback to initial preset
            synth.load_init_preset()
    else:
        print("No preset files specified - using default wavetable")

def generate_training_sample(output_path, sample_index):
    # Load random preset for different wavetable
    load_random_preset()
    
    # Randomize synth parameters
    params = randomize_synth()
    
    # Render audio
    audio = synth.render(pitch, velocity, note_dur, render_dur)
    
    # Save audio file
    wavfile.write(output_path, sample_rate, audio.T)
    
    return params, audio

# Initialize synth
synth = vita.Synth()
synth.set_bpm(bpm)

print("Vital version:", vita.version)
print(f"Total available controls: {len(synth.get_controls())}")
print(f"Training parameters: {len(TRAINING_PARAMS)}")
print("\nTraining parameters to use:")
for name in TRAINING_PARAMS.keys():
    print(f"  - {name}")

# Example: Generate a few training samples
print("\nGenerating training samples...")
#for i in range(10):
    #output_file = f"training_sample_{i}.wav"
    #params, audio = generate_training_sample(output_file, i)
    #print(f"Generated {output_file} with shape {audio.shape}")

# Example: Single sample with specific randomization
#synth.load_preset("")  # Load a preset with a specific wavetable
#params = randomize_synth() 
#info = synth.get_control_details("osc_1_smooth_interpolation")
#print(f"Options: {info.options}")  # ["Mono", "Stereo", "Ping Pong", "Mid Ping Pong"]
#audio = synth.render(pitch, velocity, note_dur, render_dur)
#wavfile.write("generated_preset.wav", sample_rate, audio.T)
#print("\nGenerated final sample: generated_preset.wav") 

#For later: To change the wavetable you can check the json file for changes when you change the wavetable in Vital. 
#Run a difference check between default preset and the preset with the new wavetable to figure out how to change the json file to change the wavetable.

# Dump current state to JSON text
preset_path = "test_osc.vital" 

with open("basic_shapes_2.txt", "r") as f:
    json_text_3 = f.read()

data = json.loads(json_text_3) 
with open("basic_shapes_comb.json", "w") as f:
    json.dump(data, f, indent=2) 
synth.load_json(json_text_3)
#json_text = synth.to_json()

#json_text = json_text.replace("version\":\"99999.9.9", "version\":\"1.5.5") #Replace with version of Vital you have

#synth.load_preset("basic_shapes_osc_2.vital")
#json_text_2 = synth.to_json()
#json_text_2 = json_text_2.replace("version\":\"99999.9.9", "version\":\"1.5.5") #Replace with version of Vital you have   

"""

with open('basic_shapes_1.txt', 'w') as f:
    f.write(json_text) 

with open('basic_shapes_2.txt', 'w') as f:
    f.write(json_text_2) 
"""
"""
with open('json_diff.txt', 'w') as f:
    diff = difflib.unified_diff(
        json_text_2.splitlines(keepends=True),
        json_text.splitlines(keepends=True),
        fromfile='init_preset',
        tofile='loaded_preset'
    ) 
    f.writelines(diff) 
"""
with open(preset_path, "w") as f:    
    f.write(json_text_3) 

#Loading in wavetables 
wavetables = {}
folder_path = "Wavetables"  # Change to your folder path
for root, dirs, files in os.walk(folder_path):
    for file in files:
        with open(os.path.join(root, file), "r") as f:
            data = json.load(f) 
            wavetable_index = 0
            wavetable_data = data['settings']["wavetables"][wavetable_index]
            wave_name = wavetable_data["name"]
            wavetables[wave_name] = wavetable_data

with open("test_brown_noise.vital", "r") as f:
    json_text_4 = f.read() 

data_1 = json.loads(json_text_4)   
data_1['settings']["wavetables"][0] = wavetables["Basic Shapes"]
data_1['settings']["wavetables"][1] = wavetables["Vital Sine"]
data_1['settings']["wavetables"][2] = wavetables["Brown Noise"]   

with open("test_osc_2.vital", "w") as f:
    json.dump(data_1, f)

with open("test.txt", "w") as f:
    json.dump(data_1, f)

