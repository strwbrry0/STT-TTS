import os
import argparse

from mic_process import STTPipeline
from signal_processor import DEFAULT_GAIN_DB, DEFAULT_BANDPASS_LOW, DEFAULT_BANDPASS_HIGH


def main():
    """
    Default values of arguments are: 
    DEFAULT_GAIN_DB = -20  
    DEFAULT_BANDPASS_LOW = 300  
    DEFAULT_BANDPASS_HIGH = 3000  
    
    """
    parser = argparse.ArgumentParser(description="Real-time speech separation and recognition")
    parser.add_argument("--model", default="src/vosk-en", help="Path to Vosk language model")
    parser.add_argument("--gain", type=float, help=f"Gain attenuation in dB (default: {DEFAULT_GAIN_DB})")
    parser.add_argument("--bandpass-low", type=int, help=f"Low frequency cutoff in Hz (default: {DEFAULT_BANDPASS_LOW})")
    parser.add_argument("--bandpass-high", type=int, help=f"High frequency cutoff in Hz (default: {DEFAULT_BANDPASS_HIGH})")
    parser.add_argument("--no-gain", action="store_true", help="Disable gain attenuation")
    parser.add_argument("--no-bandpass", action="store_true", help="Disable bandpass filter")
    
    args = parser.parse_args()
    
    
    
    try:
        processor = STTPipeline(
            language_model=args.model,
            gain_db=args.gain,
            bandpass_low=args.bandpass_low,
            bandpass_high=args.bandpass_high,
            no_gain=args.no_gain,
            no_bandpass=args.no_bandpass
            
        )
        processor.run()
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()