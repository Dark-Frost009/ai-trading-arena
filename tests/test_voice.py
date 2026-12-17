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


# ---------- voice out ----------

def test_answers_are_made_easy_to_read_aloud():
    text = ('On 2023-11-13, llm_news decided to sell 70% of its Bitcoin. Its reason: "Price fell." '
            "(rule: position limit) rule_momentum and buy-and-hold")
    spoken = voice.speakable(text)
    assert "13 November 2023" in spoken
    assert "L L M news" in spoken
    assert "rule momentum" in spoken and "buy and hold" in spoken
    assert not any(ch in spoken for ch in '()"_')
    assert "70%" in spoken and "Price fell." in spoken  # the facts themselves are not changed


def test_speakable_keeps_every_number_of_the_answer():
    """Reading aloud must not drop or change a number (dates are only reworded)."""
    from arena.qa import numbers_in
    decisions, prices = load_seasons()
    answer = answer_question("why did the news agent sell on 2023-11-13", decisions, prices)["answer"]
    assert numbers_in(voice.speakable(answer)) == numbers_in(answer.replace("2023-11-13", "13 November 2023"))


# ---------- the accuracy check's scoring ----------

def test_voice_check_questions_are_all_real_decisions():
    from evals.voice_check import QUESTIONS, outcome
    decisions, _ = load_seasons()
    assert len(QUESTIONS) == 20
    for question, agent, date in QUESTIONS:
        assert outcome(question, agent, date, decisions) == "right", question


def test_voice_check_scores_right_refused_and_wrong():
    from evals.voice_check import outcome
    decisions, _ = load_seasons()
    assert outcome("Why did the news agent sell on 13 November 2023?", "llm_news", "2023-11-13", decisions) == "right"
    assert outcome("Why did the news agent sell on 13 November?", "llm_news", "2023-11-13", decisions) == "refused"
    # Whisper heard "30" instead of "13": a real decision, but the wrong one.
    assert outcome("Why did the news agent sell on 30 November 2023?", "llm_news", "2023-11-13", decisions) == "wrong"


def test_each_spoken_answer_runs_in_its_own_process_with_a_timeout():
    """pyttsx3 can hang on its second use in one process on Windows, so every call starts
    a fresh one, and a timeout stops a stuck voice."""
    calls = []
    speaker = voice.Speaker(rate=150, timeout=30, run=lambda args, **kw: calls.append((args, kw)))
    speaker.save("Why did the news agent sell?", "q1.wav")
    speaker.save("Why did the chart agent buy?", "q2.wav")
    speaker.say("On 2023-11-13, llm_news sold.")
    assert len(calls) == 3
    assert calls[0][0][-4:] == ["150", "-1", "Why did the news agent sell?", "q1.wav"]
    assert calls[1][0][-1] == "q2.wav"
    assert calls[2][0][-1] == "On 13 November 2023, L L M news sold."  # say() makes it speakable
    assert all(kw == {"check": True, "timeout": 30} for _, kw in calls)


def test_a_chosen_voice_is_passed_to_the_tts_process():
    calls = []
    voice.Speaker(voice_number=1, run=lambda args, **kw: calls.append(args)).save("hi", "a.wav")
    assert calls[0][-3:] == ["1", "hi", "a.wav"]


def test_noise_is_added_at_the_asked_loudness_and_is_repeatable():
    speech = speech_like(2.0)
    noisy = voice.add_noise(speech, snr_db=10, seed=3)
    noise = noisy - speech
    snr = 10 * np.log10(np.mean(speech ** 2) / np.mean(noise ** 2))
    assert snr == pytest.approx(10, abs=0.2)
    assert np.array_equal(noisy, voice.add_noise(speech, snr_db=10, seed=3))  # same seed, same noise
    assert noisy.dtype == np.float32 and noisy.shape == speech.shape
