import os
import uuid
import ollama
import subprocess
import re
import logging # Import logging for better error tracking

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework import status
from django.http import FileResponse
from django.shortcuts import render # Needed for rendering HTML pages in urls.py

# --- Global Model & Engine Initializations (Loaded once when server starts) ---

# Get a logger instance specific to this module
logger = logging.getLogger(__name__)

# 1. TTS Model Initialization
# This is the most robust way to load the TTS model once for the entire application.
# Make sure 'core.apps.CoreConfig' is in your INSTALLED_APPS in settings.py
# and your core/apps.py looks something like this:
#
# # core/apps.py
# from django.apps import AppConfig
# from TTS.api import TTS
# import logging
#
# logger = logging.getLogger(__name__)
#
# class CoreConfig(AppConfig):
#     default_auto_field = 'django.db.models.BigAutoField'
#     name = 'core'
#
#     def ready(self):
#         global tts_model
#         try:
#             # Adjust model_name and gpu/cpu settings as per your setup
#             tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False, gpu=False) # Use gpu=False if no GPU
#             logger.info("TTS model loaded successfully at app startup.")
#         except Exception as e:
#             tts_model = None # Set to None if loading fails
#             logger.error(f"FAILED to load TTS model at app startup: {e}", exc_info=True)
#             logger.warning("TTS functionality will be disabled due to model loading failure.")

# For immediate testing without modifying apps.py, you can use this block.
# However, the apps.py method is production-ready.
try:
    from TTS.api import TTS
    tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False, gpu=False) # Set gpu=True if you have a GPU
    logger.info("TTS model loaded successfully as a global variable (for development).")
except ImportError:
    logger.warning("Coqui TTS library not found. TTS functionality will be disabled.")
    tts_model = None
except Exception as e:
    logger.error(f"Failed to load TTS model globally: {e}", exc_info=True)
    tts_model = None

# 2. Inflect Engine Initialization (for number to words conversion)
try:
    import inflect
    p = inflect.engine()
    logger.info("Inflect engine loaded successfully.")
except ImportError:
    logger.warning("Inflect library not found. Number-to-words conversion will be skipped.")
    p = None # Set to None if not available

# --- End Global Initializations ---


class GenerateLipSync(APIView):
    parser_classes = (MultiPartParser, FormParser)

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        logger.info(f"Running Wav2Lip: face='{input_video_path}', audio='{audio_path}', output='{output_path}'")
        abs_checkpoint_path = os.path.abspath(checkpoint_path)
        abs_input_video_path = os.path.abspath(input_video_path)
        abs_audio_path = os.path.abspath(audio_path)
        abs_output_path = os.path.abspath(output_path)
        abs_inference_dir = os.path.abspath(inference_dir)

        # Basic path existence checks before running subprocess
        if not os.path.exists(abs_checkpoint_path):
            raise FileNotFoundError(f"Wav2Lip checkpoint not found: {abs_checkpoint_path}")
        if not os.path.exists(abs_input_video_path):
            raise FileNotFoundError(f"Input face image not found: {abs_input_video_path}")
        if not os.path.exists(abs_audio_path):
            raise FileNotFoundError(f"Audio file not found: {abs_audio_path}")
        if not os.path.isdir(abs_inference_dir):
            raise FileNotFoundError(f"Wav2Lip inference directory not found: {abs_inference_dir}")

        try:
            result = subprocess.run([
                "python3", "inference.py",
                "--checkpoint_path", abs_checkpoint_path,
                "--face", abs_input_video_path,
                "--audio", abs_audio_path,
                "--outfile", abs_output_path,
                "--resize_factor", "1",       # 👈 reduces resolution to 1/2
                "--pads", "0", "10", "0", "0" # 👈 optional, reduce padding
            ], cwd=abs_inference_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True) # Added check=True

            logger.info(f"Wav2Lip stdout: {result.stdout}")
            logger.info(f"Wav2Lip stderr: {result.stderr}")

        except subprocess.CalledProcessError as e:
            error_message = (
                f"Wav2Lip subprocess failed with exit code {e.returncode}.\n"
                f"Command: {' '.join(e.cmd)}\n"
                f"Stdout: {e.stdout}\n"
                f"Stderr: {e.stderr}"
            )
            logger.error(error_message, exc_info=True)
            raise Exception(error_message)
        except Exception as e:
            logger.error(f"Error running Wav2Lip subprocess: {e}", exc_info=True)
            raise

    def post(self, request):
        # --- Initialize all potential temporary file paths to None at the start ---
        input_video_path = None
        input_audio_path = None
        tts_audio_path = None
        slowed_audio_path = None
        final_output_video_path = None
        # --- End Initialization ---

        try: # <--- This `try` block now wraps the entire core logic
            video_file = request.FILES.get('video')
            input_text = request.data.get('text')
            speaker_id = request.data.get('speaker_id') or "default"

            if not video_file or not input_text:
                logger.warning("Missing video file or text for GenerateLipSync.")
                return Response({'error': 'Video and text are required.'}, status=status.HTTP_400_BAD_REQUEST)

            base_dir = 'media/temp'
            speaker_dir = f'media/speakers/{speaker_id}'
            os.makedirs(base_dir, exist_ok=True)
            os.makedirs(speaker_dir, exist_ok=True)

            uid = str(uuid.uuid4())
            input_video_path = os.path.join(base_dir, f"{uid}_input.mp4")
            input_audio_path = os.path.join(base_dir, f"{uid}_orig.wav")
            tts_audio_path = os.path.join(base_dir, f"{uid}_tts.wav")
            final_output_video_path = os.path.join(base_dir, f"{uid}_result.mp4")

            logger.info(f"Saving uploaded video to: '{input_video_path}'")
            with open(input_video_path, 'wb') as f:
                for chunk in video_file.chunks():
                    f.write(chunk)
            logger.info("Video saved.")

            # Step 1: Extract audio from video
            logger.info(f"Extracting audio from '{input_video_path}' to '{input_audio_path}'")
            subprocess.run(["ffmpeg", "-y", "-i", input_video_path, "-q:a", "0", "-map", "a", input_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logger.info("Audio extraction complete.")

            # Step 2: Save audio and face for future use (important for GenerateFromBrowserTextToVideo)
            stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
            face_image_path = os.path.join(speaker_dir, "face.jpg")
            
            logger.info(f"Saving voice reference to: '{stored_audio_path}'")
            subprocess.run(["cp", input_audio_path, stored_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logger.info("Voice reference saved.")

            logger.info(f"Saving face image to: '{face_image_path}'")
            subprocess.run([
                "ffmpeg", "-y", "-i", input_video_path, "-ss", "00:00:01", "-vframes", "1",
                face_image_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logger.info("Face image saved.")

            # Step 3: Generate TTS audio using speaker_wav
            global tts_model
            if tts_model is None:
                 logger.critical("TTS model not loaded for GenerateLipSync.")
                 return Response({'error': 'TTS model not loaded. Check server logs.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

            logger.info(f"Generating TTS audio for input text: '{input_text}' to '{tts_audio_path}'")
            tts_model.tts_to_file(
                text=input_text,
                speaker_wav=input_audio_path,
                file_path=tts_audio_path,
                language="en"
            )
            logger.info("TTS audio generation complete.")

            # Step 4: Slow down speech using ffmpeg
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            logger.info(f"Slowing down audio '{tts_audio_path}' to '{slowed_audio_path}'")
            subprocess.run([
                "ffmpeg", "-y", "-i", tts_audio_path,
                "-filter:a", "atempo=0.90",  
                slowed_audio_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logger.info("Audio slowing complete.")

            # Step 5: Run Wav2Lip
            self.run_wav2lip_full(
                input_video_path=input_video_path,
                audio_path=slowed_audio_path,
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )
            logger.info(f"Wav2Lip video generation complete: '{final_output_video_path}'")

            # Ensure output file exists before serving
            if not os.path.exists(final_output_video_path):
                logger.error(f"Wav2Lip did not produce the expected output file: '{final_output_video_path}'")
                raise Exception(f"Wav2Lip did not produce the expected output file: {final_output_video_path}")

            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except FileNotFoundError as e:
            logger.error(f"File not found error during GenerateLipSync: {e}", exc_info=True)
            return Response({'error': f"Required file not found: {str(e)}"}, status=status.HTTP_404_NOT_FOUND)
        except subprocess.CalledProcessError as e:
            logger.error(f"Subprocess failed during GenerateLipSync: {e}", exc_info=True)
            return Response({'error': f"Processing failed: {e.stderr}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        except Exception as e:
            logger.error(f"An unexpected error occurred in GenerateLipSync: {e}", exc_info=True)
            return Response({'error': f"Internal server error: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        finally:
            # Clean up temporary files, only if they were successfully assigned and exist
            paths_to_clean = [input_video_path, input_audio_path, tts_audio_path, slowed_audio_path, final_output_video_path]
            for path in paths_to_clean:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                        logger.info(f"Cleaned up temporary file: '{path}'")
                    except Exception as e:
                        logger.error(f"Error cleaning up temporary file '{path}': {e}", exc_info=True)


class GenerateFromBrowserTextToVideo(APIView):
    parser_classes = (FormParser,) # Expects application/x-www-form-urlencoded or multipart/form-data with text fields

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        logger.info(f"Running Wav2Lip: face='{input_video_path}', audio='{audio_path}', output='{output_path}'")
        abs_checkpoint_path = os.path.abspath(checkpoint_path)
        abs_input_video_path = os.path.abspath(input_video_path)
        abs_audio_path = os.path.abspath(audio_path)
        abs_output_path = os.path.abspath(output_path)
        abs_inference_dir = os.path.abspath(inference_dir)

        # Basic path existence checks before running subprocess
        if not os.path.exists(abs_checkpoint_path):
            raise FileNotFoundError(f"Wav2Lip checkpoint not found: {abs_checkpoint_path}")
        if not os.path.exists(abs_input_video_path):
            raise FileNotFoundError(f"Input face image not found: {abs_input_video_path}")
        if not os.path.exists(abs_audio_path):
            raise FileNotFoundError(f"Audio file not found: {abs_audio_path}")
        if not os.path.isdir(abs_inference_dir):
            raise FileNotFoundError(f"Wav2Lip inference directory not found: {abs_inference_dir}")

        try:
            result = subprocess.run([
                "python3", "inference.py",
                "--checkpoint_path", abs_checkpoint_path,
                "--face", abs_input_video_path,
                "--audio", abs_audio_path,
                "--outfile", abs_output_path,
                "--resize_factor", "1",
                "--pads", "0", "10", "0", "0"
            ], cwd=abs_inference_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True) # Added check=True

            logger.info(f"Wav2Lip stdout: {result.stdout}")
            logger.info(f"Wav2Lip stderr: {result.stderr}")

        except subprocess.CalledProcessError as e:
            error_message = (
                f"Wav2Lip subprocess failed with exit code {e.returncode}.\n"
                f"Command: {' '.join(e.cmd)}\n"
                f"Stdout: {e.stdout}\n"
                f"Stderr: {e.stderr}"
            )
            logger.error(error_message, exc_info=True)
            raise Exception(error_message)
        except Exception as e:
            logger.error(f"Error running Wav2Lip subprocess: {e}", exc_info=True)
            raise

    def generate_llama_response(self, prompt):
        logger.info(f"Sending prompt to LLaMA3: '{prompt}'")
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            llama_answer = response['message']['content']
            logger.info(f"LLaMA3 response received: '{llama_answer}'")
            return llama_answer
        except Exception as e:
            logger.error(f"LLaMA 3 generation failed: {e}", exc_info=True)
            raise Exception(f"LLaMA 3 generation failed. Is Ollama running and is 'llama3' model pulled? Error: {str(e)}")

    # Helper function for number-to-words conversion
    def convert_numbers_to_words(self, text):
        global p # Use the globally initialized inflect engine
        if p is None:
            logger.warning("Inflect engine not initialized. Skipping number-to-words conversion.")
            return text # Return original text if inflect is not available
        try:
            return re.sub(r'\d+', lambda match: p.number_to_words(match.group()), text)
        except Exception as e:
            logger.warning(f"Inflect conversion failed for text: '{text}'. Error: {e}. Using original text.", exc_info=True)
            return text # Fallback to original text if inflect fails

    def post(self, request):
        # --- Initialize all potential temporary file paths to None at the start ---
        tts_audio_path = None
        slowed_audio_path = None
        final_output_video_path = None
        # --- End Initialization ---

        try: # <--- This `try` block now wraps the entire core logic
            input_text = request.data.get('text')
            speaker_id = request.data.get('speaker_id')

            if not input_text or not speaker_id:
                logger.warning("Missing 'text' or 'speaker_id' in request.")
                return Response({'error': 'Text and speaker_id are required.'}, status=status.HTTP_400_BAD_REQUEST)

            base_dir = 'media/temp'
            os.makedirs(base_dir, exist_ok=True)
            uid = str(uuid.uuid4())
            
            # Assign base paths here, these should always be set if we get past initial checks
            tts_audio_path = os.path.join(base_dir, f"{uid}_tts.wav")
            final_output_video_path = os.path.join(base_dir, f"{uid}_result.mp4")

            # 1. Generate LLaMA 3 response
            conversational_prompt = (
                f"As a helpful and friendly AI assistant, respond naturally and conversationally "
                f"to the following query. Keep your answer concise, ideally within 1-2 sentences, "
                f"and make it sound like a real person talking: \n{input_text}"
            )
            generated_answer = self.generate_llama_response(conversational_prompt)

            # 2. Validate Speaker Profile
            speaker_dir = f'media/speakers/{speaker_id}'
            stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
            face_image_path = os.path.join(speaker_dir, "face.jpg")

            if not os.path.exists(stored_audio_path) or not os.path.exists(face_image_path):
                logger.error(f"Speaker profile files not found for ID: '{speaker_id}'. Missing voice_reference.wav or face.jpg.")
                return Response({'error': f'Speaker profile not found for ID: {speaker_id}. Please register a speaker using the /generate_lipsync/ endpoint first.'}, status=status.HTTP_404_NOT_FOUND)

            # 3. Clean and Process Text for TTS
            cleaned_text = self.convert_numbers_to_words(generated_answer)
            logger.info(f"Cleaned text for TTS: '{cleaned_text}'")

            # 4. Perform Text-to-Speech (TTS)
            global tts_model # Reference the globally loaded TTS model
            if tts_model is None: # Check if model was loaded successfully at startup
                logger.critical("TTS model is not loaded. Cannot perform Text-to-Speech.")
                return Response({'error': 'TTS model not loaded or initialized. Check server startup logs.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

            logger.info(f"Generating TTS audio to: '{tts_audio_path}' using speaker: '{stored_audio_path}'")
            tts_model.tts_to_file(
                text=cleaned_text,
                speaker_wav=stored_audio_path,
                file_path=tts_audio_path,
                language="en" # Assuming English based on previous discussions
            )
            logger.info("TTS audio generation complete.")

            # 5. Slow down speech using ffmpeg
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            logger.info(f"Slowing down audio '{tts_audio_path}' to: '{slowed_audio_path}' using ffmpeg.")
            try:
                subprocess.run([
                    "ffmpeg", "-y", "-i", tts_audio_path,
                    "-filter:a", "atempo=0.90",  
                    slowed_audio_path
                ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                logger.info("Audio slowing complete.")
            except subprocess.CalledProcessError as e:
                error_message = (
                    f"FFmpeg subprocess failed with exit code {e.returncode} during audio slowing.\n"
                    f"Command: {' '.join(e.cmd)}\n"
                    f"Stdout: {e.stdout}\n"
                    f"Stderr: {e.stderr}"
                )
                logger.error(error_message, exc_info=True)
                raise Exception(error_message)

            # 6. Generate lip-synced video using Wav2Lip
            logger.info(f"Generating lip-synced video using Wav2Lip. Output: '{final_output_video_path}'")
            self.run_wav2lip_full(
                input_video_path=face_image_path,
                audio_path=slowed_audio_path, # This is now guaranteed to be set if we reached this point
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )
            logger.info(f"Wav2Lip video generation complete: '{final_output_video_path}'")

            # Ensure the output video file exists before attempting to send it
            if not os.path.exists(final_output_video_path):
                logger.error(f"Final output video file NOT found after Wav2Lip: '{final_output_video_path}'")
                raise Exception(f"Wav2Lip did not produce the expected output file: {final_output_video_path}")

            # 7. Serve the generated video
            logger.info(f"Serving generated video: '{final_output_video_path}'")
            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except FileNotFoundError as e:
            # Catch specific file-not-found errors for clearer client messages
            logger.error(f"A file required for processing was not found: {e}", exc_info=True)
            return Response({'error': f"Required file not found: {str(e)}"}, status=status.HTTP_404_NOT_FOUND)
        except subprocess.CalledProcessError as e:
            logger.error(f"Subprocess failed during video generation: {e}", exc_info=True)
            return Response({'error': f"Processing failed: {e.stderr}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        except Exception as e:
            # Catch all other exceptions, log them, and return a 500 error
            logger.error(f"An unexpected error occurred during video generation: {e}", exc_info=True)
            # You might want to return a more generic error to the user for security
            return Response({'error': f"Internal server error during video generation. Details: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        finally:
            # Clean up temporary files, only if they were successfully assigned and exist
            paths_to_clean = [tts_audio_path, slowed_audio_path, final_output_video_path]
            for path in paths_to_clean:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                        logger.info(f"Cleaned up temporary file: '{path}'")
                    except Exception as e:
                        logger.error(f"Error cleaning up temporary file '{path}': {e}", exc_info=True)


class GenerateOnlyTextAnswer(APIView):
    parser_classes = (FormParser,)

    def generate_llama_response(self, prompt):
        logger.info(f"Sending prompt to LLaMA3 for text answer: '{prompt}'")
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            llama_answer = response['message']['content']
            logger.info(f"LLaMA3 text answer received: '{llama_answer}'")
            return llama_answer
        except Exception as e:
            logger.error(f"LLaMA 3 generation failed for text answer: {e}", exc_info=True)
            raise Exception(f"LLaMA 3 generation failed. Is Ollama running and is 'llama3' model pulled? Error: {str(e)}")

    def post(self, request):
        user_input = request.data.get('text')

        if not user_input:
            logger.warning("Missing text input for GenerateOnlyTextAnswer.")
            return Response({'error': 'Text input is required.'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            # Add summarization style prompt
            summarization_prompt = f"simple in 1-2 line English sentences, only answer,always check and clarify the answer: \n{user_input}"
            generated_answer = self.generate_llama_response(summarization_prompt)
            return Response({'answer': generated_answer}, status=status.HTTP_200_OK)
        except Exception as e:
            logger.error(f"An unexpected error occurred in GenerateOnlyTextAnswer: {e}", exc_info=True)
            return Response({'error': f"Internal server error: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)