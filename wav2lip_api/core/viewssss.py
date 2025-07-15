import os
import uuid
import ollama
import subprocess
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework import status
from django.http import FileResponse
from TTS.api import TTS
import inflect
import re

class GenerateLipSync(APIView):
    parser_classes = (MultiPartParser, FormParser)

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        result = subprocess.run([
            "python3", "inference.py",
            "--checkpoint_path", os.path.abspath(checkpoint_path),
            "--face", os.path.abspath(input_video_path),
            "--audio", os.path.abspath(audio_path),
            "--outfile", os.path.abspath(output_path),
            "--resize_factor", "1",       # 👈 reduces resolution to 1/2
            "--pads", "0", "10", "0", "0" # 👈 optional, reduce padding
        ], cwd=os.path.abspath(inference_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if result.returncode != 0:
            raise Exception(f"Wav2Lip failed:\n{result.stderr}")

    def post(self, request):
        video_file = request.FILES.get('video')
        input_text = request.data.get('text')
        speaker_id = request.data.get('speaker_id') or "default"

        if not video_file or not input_text:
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

        with open(input_video_path, 'wb') as f:
            for chunk in video_file.chunks():
                f.write(chunk)

        try:
            # Step 1: Extract audio from video
            subprocess.run(["ffmpeg", "-y", "-i", input_video_path, "-q:a", "0", "-map", "a", input_audio_path], check=True)

            # Step 2: Save audio and face for future use
            stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
            subprocess.run(["cp", input_audio_path, stored_audio_path])
            subprocess.run([
                "ffmpeg", "-y", "-i", input_video_path, "-ss", "00:00:01", "-vframes", "1",
                os.path.join(speaker_dir, "face.jpg")
            ], check=True)

            # Step 3: Generate TTS audio using speaker_wav
            tts = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts")
            tts.tts_to_file(
                text=input_text,
                speaker_wav=input_audio_path,
                file_path=tts_audio_path,
                language="en"
            )
            # Step 2: Slow down speech using ffmpeg
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            subprocess.run([
                "ffmpeg", "-y", "-i", tts_audio_path,
                "-filter:a", "atempo=0.87",  
                slowed_audio_path
            ], check=True)

            if not os.path.exists(tts_audio_path):
                return Response({'error': 'TTS audio generation failed.'}, status=500)

            # Step 4: Run Wav2Lip
            self.run_wav2lip_full(
                input_video_path=input_video_path,
                audio_path=slowed_audio_path,
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )

            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except Exception as e:
            return Response({'error': str(e)}, status=500)






class GenerateFromTextOnly(APIView):
    parser_classes = (FormParser,)

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        result = subprocess.run([
            "python3", "inference.py",
            "--checkpoint_path", os.path.abspath(checkpoint_path),
            "--face", os.path.abspath(input_video_path),
            "--audio", os.path.abspath(audio_path),
            "--outfile", os.path.abspath(output_path),
            "--resize_factor", "1",       # 👈 reduce resolution for faster rendering
            "--pads", "0", "10", "0", "0" 
        ], cwd=os.path.abspath(inference_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if result.returncode != 0:
            raise Exception(f"Wav2Lip failed:\n{result.stderr}")

    def generate_llama_response(self, prompt):
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            return response['message']['content']
        except Exception as e:
            raise Exception(f"LLaMA 3 generation failed: {str(e)}")

    def post(self, request):
        user_input = request.data.get('text')
        speaker_id = request.data.get('speaker_id')

        if not user_input or not speaker_id:
            return Response({'error': 'Text and speaker_id are required.'}, status=status.HTTP_400_BAD_REQUEST)

        # Generate LLaMA 3 response from user prompt
        try:
            summarization_prompt = f"simple in 1-2 line English sentences, only answer: \n{user_input}"
            generated_answer = self.generate_llama_response(summarization_prompt)
        except Exception as e:
            return Response({'error': str(e)}, status=500)

        speaker_dir = f'media/speakers/{speaker_id}'
        stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
        face_image_path = os.path.join(speaker_dir, "face.jpg")

        if not os.path.exists(stored_audio_path) or not os.path.exists(face_image_path):
            return Response({'error': f'Speaker profile not found for ID: {speaker_id}'}, status=404)
        base_dir = 'media/temp'
        os.makedirs(base_dir, exist_ok=True)
        uid = str(uuid.uuid4())
        tts_audio_path = os.path.join(base_dir, f"{uid}_tts.wav")
        final_output_video_path = os.path.join(base_dir, f"{uid}_result.mp4")

        try:

            def convert_numbers_to_words(text):
                p = inflect.engine()
                return re.sub(r'\d+', lambda match: p.number_to_words(match.group()), text)
            
            cleaned_text = convert_numbers_to_words(generated_answer)

            # Text-to-Speech using your own voice
            tts = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts")
            tts.tts_to_file(
                text=cleaned_text,
                speaker_wav=stored_audio_path,
                file_path=tts_audio_path,
                language="en"
            )
            
            # Step 2: Slow down speech using ffmpeg
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            subprocess.run([
                "ffmpeg", "-y", "-i", tts_audio_path,
                "-filter:a", "atempo=0.87",  
                slowed_audio_path
            ], check=True)
            # Generate lip-synced video
            self.run_wav2lip_full(
                input_video_path=face_image_path,
                audio_path=slowed_audio_path,
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )

            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except Exception as e:
            return Response({'error': str(e)}, status=500)
        

        
class GenerateOnlyTextAnswer(APIView):
    parser_classes = (FormParser,)

    def generate_llama_response(self, prompt):
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            return response['message']['content']
        except Exception as e:
            raise Exception(f"LLaMA 3 generation failed: {str(e)}")

    def post(self, request):
        user_input = request.data.get('text')

        if not user_input:
            return Response({'error': 'Text input is required.'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            # Add summarization style prompt
            summarization_prompt = f"simple in 1-2 line English sentences, only answer,always check and clarify the answer: \n{user_input}"
            generated_answer = self.generate_llama_response(summarization_prompt)
            return Response({'answer': generated_answer}, status=200)
        except Exception as e:
            return Response({'error': str(e)}, status=500)

