# RealTimeSTT

voici le lien pour installer correctement RealTimeSTT : https://github.com/KoljaB/RealtimeSTT

il faut onnxruntime-gpu==1.20.0 ( le mieux c'est de verifier la compatibilité de cuda avec onnxruntime sur le site https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cuda-12x)



# VOSK STT
```shell
pip install vosk 
```

voici le lien de doc : https://alphacephei.com/vosk/install 
il faut telecharger les modeles (https://alphacephei.com/vosk/models) 


# TTS KOKORO
lien Github de kokoro: https://github.com/hexgrad/kokoro?tab=readme-ov-file
lien des voix : https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
KOKORO n'est pas Real Time 


# STT with separation and signal processing
the src folder contains the pipeline to perform signal pre-processing, separation and transcription.

The file containg the signal processing is signal_processor.py where a bandpass and an attenuation are applied. the default values are :
```python
DEFAULT_GAIN_DB = -20  
DEFAULT_BANDPASS_LOW = 300  
DEFAULT_BANDPASS_HIGH = 3000  
```
the bandpass filter used here is the sosfilt, the choice of the function was just trial and error. For more info on the filters that can be applied: https://docs.scipy.org/doc/scipy/reference/signal.html

the choice of the bandpasslow and bandpasshigh was to filter human speech.

the attenuation is recommended to be tested before and to determine the right gain to apply


Readme will still be modified 
