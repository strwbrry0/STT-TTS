#!/usr/bin/env python3
import warnings
#to ignore warnings for now        ###Optional###

# suppress the single-layer RNN/dropout warning
warnings.filterwarnings(
    "ignore",
    message=r".*dropout option adds dropout after all but last.*"
)

# suppress the weight_norm deprecation
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*weight_norm.*"
)
import argparse
import re
import sounddevice as sd
from scipy.signal import resample_poly
import numpy as np
from kokoro import KPipeline

#language model for british model replace "a" with "b" and change voice 
LANGUAGE_MODEL = {
    "en": "a",  # American English
    "fr": "f",  # French
}

#voices per language, here's the link for all voices https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
DEFAULT_VOICES = {
    "en": "af_heart",
    "fr": "ff_siwis",
}

SPEED=1.0
def synth_and_play(text: str, lang: str):
    model_code = LANGUAGE_MODEL.get(lang)
    if model_code is None:
        raise ValueError(f"Unsupported language '{lang}'. Choose from {list(LANGUAGE_MODEL)}.")

    pipeline = KPipeline(lang_code=model_code,
                         repo_id="hexgrad/Kokoro-82M")
    
    #pick voice according to language chosen 
    voice = DEFAULT_VOICES.get(lang)
    if voice is None:
        raise ValueError(f"No default voice for '{lang}'")

    #generate and play each chunk immediately
    for _, _, audio in pipeline(
        text,
        voice=voice,
        speed=SPEED,
        split_pattern=r"\n+"
    ):
        #Kokoro outputs at 16 kHz float32
        audio_16k = resample_poly(audio, up=16000, down=24000)
        sd.play(audio_16k.astype(np.float32), samplerate=16000)
        
        #if sample rate is not an issue use directly 24 kHz
        #sd.play(np.asarray(audio, dtype="float32"), samplerate=24000)
        
        sd.wait()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time Kokoro TTS."
    )
    parser.add_argument(
        "-l", "--lang",
        choices=list(LANGUAGE_MODEL.keys()),
        required=True,
        help="Language: 'en' or 'fr'."
    )
    parser.add_argument(
        "-t", "--text",
        required=True,
        help="Text to synthesize"
    )


    args = parser.parse_args()
    #convert "\\n" sequences into big pause ( new line )
    text = re.sub(r"\\n", "\n", args.text) #replace \\n with whatever you prefer

    try:
        synth_and_play(text, lang=args.lang)
    except KeyboardInterrupt:
        pass
