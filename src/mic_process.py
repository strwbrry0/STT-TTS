import numpy as np
import sounddevice as sd
import torch

import queue
import threading
import json
import os
import time

from asteroid.models import ConvTasNet
from vosk import Model, KaldiRecognizer

from signal_processor import SignalProcessor, SAMPLE_RATE

# Constant
CHUNK_SIZE = 8000  # 500ms chunks at 16kHz


class STTPipeline:
    def __init__(self, language_model="vosk-en", gain_db=None, bandpass_low=None, bandpass_high=None,  no_gain=False, no_bandpass=False):
        """
        Initialize the microphone processor with separation and recognition models.
        
        Args:
            language_model (str): Path to Vosk language model directory
            gain_db (float): Gain attenuation in dB 
            bandpass_low (int): Low frequency cutoff for bandpass filter
            bandpass_high (int): High frequency cutoff for bandpass filter
            no_bandpass (bool): Disable bandpass filter if True
            no_gain (bool): Disable gain attenuation if True
        """
        self._initialize_separation_model()
        self._initialize_recognition_models(language_model)
        self._initialize_signal_processor(gain_db, bandpass_low, bandpass_high, no_gain, no_bandpass)
        self._initialize_queues()
        self._set_control_flags()

    # ===========================Initialization Methods===========================
    def _initialize_separation_model(self):
        """
        Initialize the ConvTasNet separation model, see : https://huggingface.co/models?other=ConvTasNet
        
        """
        self.separator = ConvTasNet.from_pretrained("JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.separator.to(device).eval()

    def _initialize_recognition_models(self, language_model_path):
        """
        Initialize Vosk recognition models for both channels
        
        """
        if not os.path.exists(language_model_path):
            raise FileNotFoundError(f"Vosk model not found at {language_model_path}")
        
        vosk_model = Model(language_model_path)
        self.recognizers = [
            KaldiRecognizer(vosk_model, SAMPLE_RATE),  # Channel 1
            KaldiRecognizer(vosk_model, SAMPLE_RATE)   # Channel 2
        ]
    def _initialize_signal_processor(self, gain_db, bandpass_low, bandpass_high, no_gain, no_bandpass):
        """
        Initialize the signal processor for pre-processing
        
        """
        # Determine what to enable based on arguments
        
        enable_gain = not no_gain
        enable_bandpass = not no_bandpass
        
        self.signal_processor = SignalProcessor(
            gain_db=gain_db,
            bandpass_low=bandpass_low,
            bandpass_high=bandpass_high,
            enable_gain=enable_gain,
            enable_bandpass=enable_bandpass
        )
        
        # Print processing settings
        print("Signal processing configuration:")
        if enable_gain:
            print(f"Gain: {gain_db if gain_db is not None else self.signal_processor.gain_db} dB")
        else:
            print("Gain: Disabled")
            
        if enable_bandpass:
            if bandpass_low and bandpass_high:
                print(f"Bandpass: [{bandpass_low}-{bandpass_high}] Hz")
            else:
                print(f"Bandpass: [{self.signal_processor.bandpass_low}-{self.signal_processor.bandpass_high}] Hz")
        else:
            print("Bandpass: Disabled")
    

    def _initialize_queues(self):
        """
        Initialize audio queues for each channel
        
        """
        self.queues = [queue.Queue(), queue.Queue()]

    def _set_control_flags(self):
        """
        Set runtime control flags
        
        """
        self.running = True

    # ===========================Audio Processing Methods===========================
    def audio_callback(self, indata, frames, time_info, status):
        """
        Callback function for raw microphone input. should be adapted to Linux setup 
        
        Args:
            indata: Input audio data buffer
            frames: Number of frames in buffer
            time_info: Timing information
            status: Audio status flags
        """
        if status:
            print(f"Audio status: {status}")
        
        # Convert raw bytes to numpy array (stereo, int16)
        audio = np.frombuffer(indata, dtype=np.int16)
        audio = audio.reshape(-1, 2)  # Convert to stereo channels
        
        # Split channels and put in separate queues
        self.queues[0].put(audio[:, 0].copy())  # Channel 1
        self.queues[1].put(audio[:, 1].copy())  # Channel 2

    def process_channel(self, channel_index):
        
        """
        Process audio for a single channel with separation and recognition.
        
        Args:
            channel_index (int): Channel index (0 or 1)
        """
        while self.running:
            try:
                self._process_single_chunk(channel_index)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Channel {channel_index + 1} processing error: {e}")

    def _process_single_chunk(self, channel_index):
        """
        Process a single audio chunk for the specified channel
        
        Args:
            channel_index (int): Channel index (0 or 1)
        """
        # Get raw audio chunk for this channel
        chunk = self.queues[channel_index].get(timeout=0.1)
        
        # Convert to float32 for processing
        audio_float = chunk.astype(np.float32) / 32768.0
        
        # Apply signal pre-processing (bandpass + gain)
        processed_audio = self.signal_processor.process_audio(audio_float, channel_index)
        
        # Ensure the data is still float32 before sending to model
        processed_audio = processed_audio.astype(np.float32)
        
        # Process through separation model
        separated_audio = self._apply_separation(processed_audio)
        
        # Convert back to PCM for Vosk recognition
        pcm_audio = self._convert_to_pcm(separated_audio)
        
        # Perform speech recognition
        self._perform_recognition(channel_index, pcm_audio)

    def _apply_separation(self, audio_data):
        """
        Apply source separation to audio data
        
        """
        with torch.no_grad():
            # Convert to tensor and ensure it's float32
            input_tensor = torch.from_numpy(audio_data).unsqueeze(0).unsqueeze(0)
            input_tensor = input_tensor.float()  # Convert to float32
            
            device = next(self.separator.parameters()).device
            input_tensor = input_tensor.to(device)
            separated = self.separator.separate(input_tensor)
        
        # Get first separated source
        return separated.squeeze(0).cpu().numpy()[0]

    def _convert_to_pcm(self, audio_data):
        """
        Convert float audio to PCM format
        
        """
        return (audio_data * 32767).astype(np.int16)

    def _perform_recognition(self, channel_index, pcm_audio):
        """
        Perform speech recognition on PCM audio
        
        """
        recognizer = self.recognizers[channel_index]
        
        if recognizer.AcceptWaveform(pcm_audio.tobytes()):
            result = json.loads(recognizer.Result())
            if result.get('text'):
                print(f"mic{channel_index + 1}_spk1: {result['text']}")
                
                

    # ===========================Main Runtime Methods===========================
    def run(self):
        
        # Reset filter states 
        for channel in range(2):
            self.signal_processor.reset_filter_state(channel)
            
        # Start processing threads for each channel
        processing_threads = self._start_processing_threads()
        
        # Start audio stream
        self._run_audio_stream()
        
        # Cleanup
        self._cleanup(processing_threads)

    def _start_processing_threads(self):
        """
        Start processing threads for each audio channel
        
        """
        threads = [
            threading.Thread(target=self.process_channel, args=(0,), daemon=True),
            threading.Thread(target=self.process_channel, args=(1,), daemon=True)
        ]
        
        for thread in threads:
            thread.start()
            
        return threads

    def _run_audio_stream(self):
        """
        Start and manage the audio input stream
        
        """
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=2,  # Stereo input
            dtype='int16',
            blocksize=CHUNK_SIZE,
            callback=self.audio_callback
        ):
            print("Starting.")
            try:
                while self.running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\nStopping.")

    def _cleanup(self, threads):
        """
        Clean up resources and wait for threads to finish
        
        """
        # Reset filter states 
        for channel in range(2):
            self.signal_processor.reset_filter_state(channel)
            
            
        self.running = False
        for thread in threads:
            thread.join()