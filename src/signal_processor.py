import numpy as np
from scipy import signal


# Constants
# Default signal processing parameters
SAMPLE_RATE = 16000
DEFAULT_GAIN_DB = -20  
DEFAULT_BANDPASS_LOW = 300  
DEFAULT_BANDPASS_HIGH = 3000  


class SignalProcessor:
    def __init__(self, gain_db=None, bandpass_low=None, bandpass_high=None, enable_gain=True, enable_bandpass=True):
        
        self.gain_db = gain_db if gain_db is not None else DEFAULT_GAIN_DB
        self.bandpass_low = bandpass_low if bandpass_low is not None else DEFAULT_BANDPASS_LOW
        self.bandpass_high = bandpass_high if bandpass_high is not None else DEFAULT_BANDPASS_HIGH
        self.enable_gain = enable_gain
        self.enable_bandpass = enable_bandpass
        
        # Calculate gain factor from dB
        self.gain_factor = 10**(self.gain_db / 20.0)
        
        # Design bandpass filter if enabled
        if self.enable_bandpass and self.bandpass_low and self.bandpass_high:
            nyquist = 0.5 * SAMPLE_RATE
            low = max(1.0, self.bandpass_low) / nyquist  # to make sure we're at least 1Hz
            high = min(nyquist - 1.0, self.bandpass_high) / nyquist  # to make sure we're below nyquist
            
            # High order filter (4) in second-order sections (sos) , can experiment with other setups, see apply_bandpass docstring
            self.sos = signal.butter(4, [low, high], btype='band', output='sos')
            
            # Initialize filter state for each channel
            self.filter_states = [np.zeros((self.sos.shape[0], 2)) for _ in range(2)]
        else:
            self.sos = None
            self.filter_states = None
        
        # For debugging noise issues
        self.original_rms = 0
        self.processed_rms = 0
    
    def calculate_rms(self, audio_data):
        """
        Calculate RMS level of audio data
        
        """
        return np.sqrt(np.mean(np.square(audio_data)))
    
    def apply_gain(self, audio_data):
        """
        Apply gain adjustment to audio data
        
        """
        if not self.enable_gain:
            return audio_data
        
        # Calculate RMS before gain for monitoring
        self.original_rms = self.calculate_rms(audio_data)
        
        # Apply gain
        processed = audio_data * self.gain_factor
        
        # Because attenuation introduces white noise
        # If we're attenuating significantly, check if we're amplifying noise floor
        if self.gain_db < -10 and self.original_rms < 0.001:  # Very quiet signal
            # Consider this might be mostly noise, apply gentle noise gate
            threshold = 0.0005
            gain_reduction = max(0.1, 1.0 + (self.gain_db / 20.0))  # Further reduce very quiet signals
            if self.original_rms < threshold:
                processed = processed * gain_reduction
        return processed
    
    def apply_bandpass(self, audio_data, channel):
        """
        Apply bandpass filter to audio data using sosfilt, for other filters to test : https://docs.scipy.org/doc/scipy/reference/signal.html
        
        """
        if not self.enable_bandpass or self.sos is None:
            return audio_data
            
        try:
            # Apply filter using second-order sections (more stable)
            filtered, self.filter_states[channel] = signal.sosfilt(
                self.sos, audio_data, zi=self.filter_states[channel]
            )
            return filtered
        except ValueError as e:
            # Reset filter state if there's an issue
            print(f"Filter state error, resetting: {e}")
            self.filter_states[channel] = np.zeros((self.sos.shape[0], 2))
            return audio_data
    
    def process_audio(self, audio_data, channel):
        """
        Apply all signal processing steps to audio data
        
        """
        # Make a copy to avoid modifying original data
        processed = audio_data.copy().astype(np.float32)
        
        # Apply bandpass filter first to remove out-of-band noise (if enabled)
        if self.enable_bandpass and self.sos is not None:
            processed = self.apply_bandpass(processed, channel)
        
        # Then apply gain to the cleaned signal (if enabled)
        if self.enable_gain:
            processed = self.apply_gain(processed)
        
        # Calculate RMS after processing for monitoring
        self.processed_rms = self.calculate_rms(processed)
        
        return processed
        
        
    
    def reset_filter_state(self, channel):
        """
        Reset filter state for a channel
        
        """
        if self.filter_states is not None:
            self.filter_states[channel] = np.zeros((self.sos.shape[0], 2))