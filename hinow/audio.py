"""Audio resource (TTS and STT)"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union, List
from pathlib import Path

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class SpeechResponse:
    audio_url: Optional[str] = None
    audio_data: Optional[bytes] = None
    duration: Optional[float] = None
    provider: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "SpeechResponse":
        inner = data.get("data", data)
        urls = inner.get("urls", [])
        return cls(
            audio_url=urls[0] if urls else None,
            duration=inner.get("duration"),
            provider=inner.get("provider"),
        )


@dataclass
class TranscriptionResponse:
    text: str
    language: Optional[str] = None
    duration: Optional[float] = None
    segments: Optional[list] = None

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptionResponse":
        inner = data.get("data", data)
        return cls(
            text=inner.get("text", ""),
            language=inner.get("language"),
            duration=inner.get("duration"),
            segments=inner.get("segments"),
        )


class Speech:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        *,
        model: str,
        input: str,
        voice: Optional[str] = None,
        voice_id: Optional[str] = None,
        voice_gender: Optional[str] = None,
        language: Optional[str] = None,
        speed: Optional[float] = None,
        output_format: Optional[str] = None,
        **kwargs,
    ) -> SpeechResponse:
        """
        Generate speech from text.

        Args:
            model: TTS model ID (e.g., "inworld/tts-1.5-max")
            input: Text to convert to speech
            voice: Voice ID (alias for voice_id)
            voice_id: Voice identifier
            voice_gender: Voice gender ("male" or "female")
            language: Language (e.g., "English", "Spanish")
            speed: Speaking speed (0.25-4.0)
            output_format: Output format (mp3, wav, etc.)

        Returns:
            SpeechResponse with audio URL

        Example:
            response = client.audio.speech.create(
                model="inworld/tts-1.5-max",
                input="Hello, welcome to HINOW AI!",
                voice_id="Ashley",
                voice_gender="female",
                language="English"
            )
            print(response.audio_url)
        """
        payload = {
            "model": model,
            "prompt": input,  # API uses "prompt" not "input"
        }

        parameters = {}

        if voice is not None:
            parameters["voice_id"] = voice
        if voice_id is not None:
            parameters["voice_id"] = voice_id
        if voice_gender is not None:
            parameters["voice_gender"] = voice_gender
        if language is not None:
            parameters["language"] = language
        if speed is not None:
            parameters["speed"] = str(speed)
        if output_format is not None:
            parameters["output_format"] = output_format

        parameters.update(kwargs)

        if parameters:
            payload["parameters"] = parameters

        response = self._client._client.post("/v1/audio/speech", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return SpeechResponse.from_dict(response.json())


class Transcriptions:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        *,
        model: str,
        file: Optional[Union[str, Path, bytes]] = None,
        audio_url: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs,
    ) -> TranscriptionResponse:
        """
        Transcribe audio to text.

        Args:
            model: STT model ID (e.g., "openai/whisper-large-v3")
            file: Audio file path or bytes
            audio_url: URL to audio file
            language: Language hint (ISO-639-1 code)

        Returns:
            TranscriptionResponse with transcribed text

        Example:
            response = client.audio.transcriptions.create(
                model="openai/whisper-large-v3",
                audio_url="https://example.com/audio.mp3"
            )
            print(response.text)
        """
        payload = {
            "model": model,
        }

        if audio_url:
            payload["audio_url"] = audio_url
        elif file:
            if isinstance(file, (str, Path)):
                import base64
                with open(file, "rb") as f:
                    audio_data = base64.b64encode(f.read()).decode()
                payload["audio"] = audio_data
            elif isinstance(file, bytes):
                import base64
                payload["audio"] = base64.b64encode(file).decode()

        parameters = {}

        if language is not None:
            parameters["language"] = language

        parameters.update(kwargs)

        if parameters:
            payload["parameters"] = parameters

        response = self._client._client.post("/v1/audio/transcriptions", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return TranscriptionResponse.from_dict(response.json())


class Audio:
    def __init__(self, client: "Hinow"):
        self.speech = Speech(client)
        self.transcriptions = Transcriptions(client)
