#!/usr/bin/env python3
import argparse
import json
import os
import time
import math
from datetime import datetime

import sounddevice as sd
import webrtcvad
from vosk import Model, KaldiRecognizer

#constants
SAMPLE_RATE      = 16000
FRAME_MS         = 30
FRAME_SIZE       = int(SAMPLE_RATE * FRAME_MS / 1000)
SILENCE_LIMIT_MS = 2000   #2 seconds is for my tests ( time long enough that i can notice it ) in papers usually it's 400
SILENCE_FRAMES   = SILENCE_LIMIT_MS // FRAME_MS  
N_BEST           = 4   # returns n best results 
MODEL_PATH= {"en": "vosk-en",
             "fr": "vosk-fr"}

def record_until_silence():
    vad = webrtcvad.Vad(1)
    triggered = False
    silent_count = 0
    frames = []

    with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SIZE
    ) as stream:
        print("Listening…")
        while True:
            data, _ = stream.read(FRAME_SIZE)
            pcm = data.tobytes()
            is_speech = vad.is_speech(pcm, SAMPLE_RATE)

            if not triggered:
                if is_speech:
                    triggered = True
                    frames.append(pcm)
            else:
                frames.append(pcm)
                if is_speech:
                    silent_count = 0
                else:
                    silent_count += 1
                if silent_count > SILENCE_FRAMES:
                    break

    print("Finished recording")
    return b"".join(frames)


def main():
    parser = argparse.ArgumentParser(description="vosk stt")
    parser.add_argument("--lang", choices= MODEL_PATH.keys(), required=True,
                        help="path to Vosk model folder")
    parser.add_argument("--nlu-input", default="nlu_input.txt",
                        help="File to overwrite with top-N results for the nlu input")
    parser.add_argument("--log", default="transcription_log.txt",
                        help="File to append session log")
    args = parser.parse_args()

    #load Vosk model I'm using the tiniest models that work on Rpi
    model_path = MODEL_PATHS.get(args.lang)
    if not os.path.isdir(model_path):
        raise SystemExit(f"Model path not found for language '{args.lang}': {model_path}")
    model = Model(model_path)
    print(f"Loaded Vosk model from {args.model_path}")
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)

    try:
        while True:
            #record audio
            pcm_bytes = record_until_silence()

            #recognize with Vosk
            rec = KaldiRecognizer(model, SAMPLE_RATE)
            rec.SetMaxAlternatives(N_BEST)
            rec.AcceptWaveform(pcm_bytes)
            res = json.loads(rec.FinalResult())

            #extract n best results
            alts = res.get("alternatives",
                           [{"text": res.get("text",""), "confidence": 1.0}])
            top = alts[:N_BEST]

            #normalize confidences via softmax
            raw_scores = [hyp.get("confidence", 0.0) for hyp in top]
            m = max(raw_scores)
            exp_scores = [math.exp(s - m) for s in raw_scores]
            sum_exp = sum(exp_scores) or 1e-6
            norm_scores = [round(es / sum_exp, 2) for es in exp_scores]

            # rebuild top with normalized scores
            normalized = []
            for i, hyp in enumerate(top):
                txt = hyp.get("text","").strip()
                c   = norm_scores[i]
                normalized.append({"text": txt, "confidence": c})

            #nlu input file  this one gets updated (overwritten)
            with open(args.nlu_input, "w", encoding="utf-8") as f_nlu:
                for hyp in normalized:
                    f_nlu.write(f"[{hyp['confidence']}] {hyp['text']}\n")

            #log this one gets modified (append)
            with open(args.log, "a", encoding="utf-8") as f_log:
                for hyp in normalized:
                    f_log.write(f" [{hyp['confidence']}] {hyp['text']}\n")

            #printing 
            print(f" Top {N_BEST}:")
            for idx, hyp in enumerate(normalized, 1):
                print(f"  {idx}. [{hyp['confidence']}] {hyp['text']}")
            
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n Stopped by user.")

if __name__ == "__main__":
    main()
