import os
import json
import argparse
import time
from RealtimeSTT import AudioToTextRecorder

class SpeechToText:
    def __init__(self, language="en", log_path=None, 
                 model=None, silence_duration=0.4,
                 use_realtime=False):
        
        self.language = language
        self.log_path = log_path
        
        # Set model according to language
        
        if language == "en":
            self.model = "tiny.en"  # English-specific model
        else:
            self.model = "small"    # model for French (general)

            
        self.silence_duration = silence_duration
        self.use_realtime = use_realtime
        self.recorder = None
        self.is_listening = False
        self.last_text = ""
        
    def initialize(self):
        try:
            # Define callbacks
            def on_start():
                
                print("Recording started...")
            
            def on_stop():
                
                print("Recording stopped.")
            
            def on_realtime_update(text):
                
                print(f"Realtime: {text}")

            
            # Create the recorder with appropriate settings
            self.recorder = AudioToTextRecorder(
                model=self.model,
                language=self.language,
                post_speech_silence_duration=self.silence_duration,
                on_recording_start=on_start,
                on_recording_stop=on_stop,
                ensure_sentence_starting_uppercase=True,
                ensure_sentence_ends_with_period=True,
                enable_realtime_transcription=self.use_realtime,
                on_realtime_transcription_update=on_realtime_update if self.use_realtime else None
            )
            return True
        except Exception as e:
            
            print(f"Error initializing STT: {e}")

    
    def start_listening(self):
        if not self.recorder:
            if not self.initialize():
                return False
        
        try:
            self.recorder.start()
            self.is_listening = True
            return True
        except Exception as e:
            print(f"Error starting STT: {e}")

    
    def stop_listening(self):
        if self.recorder and self.is_listening:
            try:
                self.recorder.stop()
                self.is_listening = False
                return True
            except Exception as e:
                print(f"Error stopping STT: {e}")
                return False
        return True
    
    def get_transcription(self):
        if not self.recorder:
            if not self.initialize():
                return None
        
        try:
            
            with self.recorder as recorder:
                # This will automatically start recording,
                # detect silence, and stop recording
                text = recorder.text()
                
                # Log transcription 
                if text and self.log_path:
                    self._log_transcription(text)
                
                return text
        except Exception as e:
            print(f"Error in transcription: {e}")

            return None
    
    def get_continuous_transcription(self, callback=None):

        if not self.recorder:
            if not self.initialize():
                return False
        
        try:
            # If a callback is provided, use it
            if callback:
                self.recorder.text(callback)
                return True
            else:
                # Otherwise just get the text directly
                text = self.recorder.text()
                
                # Log transcription 
                if text and self.log_path:
                    self._log_transcription(text)
                
                # a json format
                #result = {"text": text}
                #print(f"STT_OUTPUT:{json.dumps(result)}")
                print(text)
                return True
                
        except Exception as e:
            
            print(f"Error in continuous transcription: {e}")

            return False
    
    def _log_transcription(self, text):

        try:
            
            log_entry = f" {text}\n"
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            
            # Append to log file
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(log_entry)
        except Exception as e:

            print(f"Error logging transcription: {e}")


    def cleanup(self):
        
        if self.recorder:
            try:
                self.recorder.shutdown()
            except Exception as e:
                print(f"Error shutting down recorder: {e}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech-to-Text module")
    parser.add_argument("--language", default="en", help="Language code (en, fr)")
    parser.add_argument("--log-path", default="../logs/transcript.txt", help="Path to save logs")
    parser.add_argument("--model", help="Model to use for transcription en or fr")
    parser.add_argument("--use-realtime", action="store_true", help="Use realtime transcription")
    args = parser.parse_args()
    

    stt = SpeechToText(
        language=args.language,
        log_path=args.log_path,
        model=args.model,
        use_realtime=args.use_realtime
    )
    
    if stt.initialize():
  

        print("Listening ...")

        
        # Define callback for processing transcribed text
        def process_text(text):
            if text and text.strip():
                print(text)
                stt._log_transcription(text)
                #result = {"text": text}
                #print(f"STT_OUTPUT:{json.dumps(result)}")
        
        try:
            # Use continuous transcription with callback
            while True:
                stt.get_continuous_transcription(process_text)
                time.sleep(0.1)  # Small delay to prevent CPU hogging
                
        except KeyboardInterrupt:

            print("stt interrupted")

        finally:
            stt.cleanup()