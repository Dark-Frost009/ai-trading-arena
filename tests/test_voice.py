"""Tests for voice in (arena/voice.py). No microphone and no Whisper model are needed:
a fake transcriber stands in for Whisper, so these test OUR code, not Whisper's accuracy.
(How often Whisper mishears a question is measured separately, on the laptop.)"""

import numpy as np
import pytest

from arena import voice
from arena.qa import answer_question, load_seasons


class FakeTranscriber:
    """Pretends to be Whisper: returns a fixed text, and checks silence like the real one."""

    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        if isinstance(audio, np.ndarray) and voice.is_silent(audio):
            raise voice.NothingHeard("silent")
        if not self.text:
            raise voice.NothingHeard("no words")
        return self.text


def speech_like(seconds=1.0):
    t = np.linspace(0, seconds, int(voice.SAMPLE_RATE * seconds), dtype=np.float32)
    return 0.3 * np.sin(2 * np.pi * 220 * t)


def test_silence_is_detected():
    assert voice.is_silent(np.zeros(16_000, dtype=np.float32))
    assert voice.is_silent(np.full(16_000, 0.001, dtype=np.float32))  # a muted mic still has a little noise
    assert voice.is_silent(np.array([], dtype=np.float32))
    assert not voice.is_silent(speech_like())


def test_the_real_transcriber_refuses_silence_before_loading_whisper():
    """A silent recording is caught first, so no model is loaded (or downloaded) for nothing."""
    t = voice.Transcriber()
    with pytest.raises(voice.NothingHeard, match="silent"):
        t.transcribe(np.zeros(16_000, dtype=np.float32))
    assert t._model is None


def test_a_spoken_question_gets_the_same_answer_as_the_typed_one():
    decisions, prices = load_seasons()
    question = "Why did the news agent sell on 13 November 2023?"
    typed = answer_question(question, decisions, prices)["answer"]
    heard, spoken = voice.ask_by_voice(FakeTranscriber(question),
                                       lambda q: answer_question(q, decisions, prices)["answer"],
                                       speech_like())
    assert heard == question
    assert spoken == typed


def test_whisper_style_text_is_understood():
    """How Whisper usually writes a spoken question: words for the agent, '13th', a comma."""
    decisions, prices = load_seasons()
    heard = "Why did the LLM news agent sell on November 13th, 2023?"
    assert answer_question(heard, decisions, prices)["facts"]["date"] == "2023-11-13"


def test_nothing_heard_is_reported_not_answered():
    calls = []
    with pytest.raises(voice.NothingHeard):
        voice.ask_by_voice(FakeTranscriber(""), calls.append, speech_like())
    assert calls == []  # the Q&A was never asked


def test_the_vocabulary_hint_has_no_date_whisper_could_copy():
    assert not any(ch.isdigit() for ch in voice.VOCABULARY_HINT)
