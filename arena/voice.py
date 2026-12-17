"""Voice in and out: turn a spoken question into text (faster-whisper), and read the answer aloud (pyttsx3).

Words used here:
- "Speech-to-text" (STT): a model that listens to audio and writes down the words.
- Whisper: an open speech-to-text model. faster-whisper is a free Python package that runs
  it quickly on a normal CPU. Everything runs on this computer: no account, no API key,
  no cost, and your voice never leaves the laptop.
- Sample rate: how many times per second the microphone level is measured. Whisper
  expects 16,000 per second, mono (one channel).

The text that comes out goes into exactly the same Q&A as a typed question (arena/qa.py),
so voice adds no new way to get a wrong answer: if Whisper mishears the date, the Q&A
either says it can't find that decision or answers about the date it heard, and the
"Heard: ..." line shows you what it heard.

The heavy packages (faster-whisper, sounddevice, pyttsx3) are only imported when they are used,
so the tests and the rest of the project run without them. Install them with:
    pip install -r requirements-voice.txt
The first run downloads the Whisper model once (base.en is about 145 MB).
"""

import re
import subprocess
import sys

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_SECONDS = 7
DEFAULT_MODEL = "base.en"   # English-only, small and fast on a CPU; "small.en" is more accurate but ~3x bigger
SILENCE_LEVEL = 0.01        # loudest sample below this (on a -1..1 scale) means we heard nothing

# Whisper can be given an "initial prompt": example text that makes it more likely to spell
# our own words the way the Q&A expects ("LLM", "llm_news"), instead of "Ella Lem".
VOCABULARY_HINT = ("Questions about trading agents: the news agent, the chart agent, LLM momentum, "
                   "LLM cautious, rule momentum, rule cautious, buy and hold, all cash.")
# No example date in the hint on purpose: Whisper sometimes copies prompt text into the
# transcript when the audio is unclear, and a made-up date would answer the wrong question.


class NothingHeard(ValueError):
    """The recording was silent, or Whisper found no words in it."""


def is_silent(audio: np.ndarray, level: float = SILENCE_LEVEL) -> bool:
    """True if the recording never gets louder than `level` (microphone muted or unplugged)."""
    return audio.size == 0 or float(np.max(np.abs(audio))) < level


def record(seconds: float = DEFAULT_SECONDS, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Record from the default microphone. Returns mono float32 audio between -1 and 1."""
    import sounddevice as sd  # only needed for the microphone

    frames = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()  # block until the recording is finished
    return frames[:, 0]


class Transcriber:
    """Turns audio (a numpy array or a path to a .wav file) into text with faster-whisper.

    The model is loaded the first time it is used, then kept, so asking several questions
    in a row only loads it once."""

    def __init__(self, model_size: str = DEFAULT_MODEL, device: str = "cpu", compute_type: str = "int8"):
        # int8: store the model's numbers in 8 bits instead of 32. About 4x less memory,
        # faster on a CPU, and for speech-to-text the accuracy loss is small.
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # only needed for voice

            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio) -> str:
        if isinstance(audio, np.ndarray) and is_silent(audio):
            raise NothingHeard("The recording was silent. Is the microphone on and selected?")
        segments, _info = self._load().transcribe(
            audio, language="en", beam_size=5, vad_filter=True,  # vad: skip silent parts
            initial_prompt=VOCABULARY_HINT, temperature=0)
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            raise NothingHeard("Whisper heard no words. Try again, a little closer to the microphone.")
        return text


def add_noise(audio: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add random hiss so the speech is `snr_db` decibels louder than the noise.

    SNR (signal-to-noise ratio): 20 dB is a quiet room, 10 dB is a noisy one (a fan, a
    street outside), 0 dB means the noise is as loud as the voice. Used by the voice check
    to make clean synthetic speech harder, a little closer to a real laptop microphone."""
    audio = np.asarray(audio, dtype=np.float32)
    speech_power = float(np.mean(audio ** 2))
    noise_power = speech_power / (10 ** (snr_db / 10))
    noise = np.random.default_rng(seed).normal(0.0, np.sqrt(noise_power), audio.shape)
    return (audio + noise).astype(np.float32)


def ask_by_voice(transcriber, answer_text, audio) -> tuple[str, str]:
    """Spoken question -> (what was heard, the answer). `answer_text` is a function
    question -> answer, the same one the typed Q&A uses."""
    heard = transcriber.transcribe(audio)
    return heard, answer_text(heard)


# ---------- voice out: read the answer aloud ----------

_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December"]
_AGENT_NAME = re.compile(r"\bllm_(\w+)")


def speakable(text: str) -> str:
    """Rewrite an answer so a speech voice reads it naturally.

    "2023-11-13" -> "13 November 2023", "llm_news" -> "L L M news", "rule_momentum" ->
    "rule momentum", and the "(rule: ...)" and "(The agents see ...)" asides are kept but the
    brackets and quote marks are dropped, because voices read them badly or not at all."""
    text = _ISO_DATE.sub(lambda m: f"{int(m.group(3))} {_MONTH_NAMES[int(m.group(2)) - 1]} {m.group(1)}", text)
    text = _AGENT_NAME.sub(lambda m: f"L L M {m.group(1)}", text)
    text = re.sub(r"\b(rule|buy|all)[_-](\w+)", lambda m: f"{m.group(1)} {m.group(2)}", text)
    text = text.replace("buy and-hold", "buy and hold").replace("-and-", " and ")
    text = re.sub(r"[()\"]", "", text)
    return re.sub(r"\s+", " ", text).strip()


# The pyttsx3 job, run in its own short Python process each time (see Speaker below).
# argv: rate, voice number (-1 = the default voice), text, and an optional .wav path
# (no path = play through the speakers). The voice number wraps around the voices installed.
_TTS_SCRIPT = """
import sys
import pyttsx3
engine = pyttsx3.init()
engine.setProperty("rate", int(sys.argv[1]))
if int(sys.argv[2]) >= 0:
    voices = engine.getProperty("voices")
    engine.setProperty("voice", voices[int(sys.argv[2]) % len(voices)].id)
if len(sys.argv) > 4:
    engine.save_to_file(sys.argv[3], sys.argv[4])
else:
    engine.say(sys.argv[3])
engine.runAndWait()
"""


class Speaker:
    """Reads text aloud with pyttsx3, which uses the voices built into Windows (SAPI5).
    Offline and free.

    Each call runs pyttsx3 in a fresh, short-lived Python process. Why: on Windows, the
    second runAndWait() on the same pyttsx3 engine can hang forever (we hit this: the
    first .wav was saved in 0.5 s, the second never finished). A new process per call
    avoids it, and the timeout means a stuck voice can never freeze the program."""

    def __init__(self, rate: int = 175, timeout: float = 60, run=None, voice_number: int = -1):
        self.rate = rate  # words per minute; the default is about 200, a little fast
        self.voice_number = voice_number  # which installed Windows voice; -1 = the default one
        self.timeout = timeout
        self._run = run or subprocess.run  # tests pass a fake here

    def _speak(self, text: str, path=None) -> None:
        args = [sys.executable, "-c", _TTS_SCRIPT, str(self.rate), str(self.voice_number), text]
        if path is not None:
            args.append(str(path))
        self._run(args, check=True, timeout=self.timeout)

    def say(self, text: str) -> None:
        self._speak(speakable(text))

    def save(self, text: str, path) -> None:
        """Write the spoken text to a .wav file instead of the speakers (used by the accuracy check)."""
        self._speak(text, path)
