# Voice check: does Whisper hear the question well enough?

20 fixed questions about real logged decisions. faster-whisper on CPU.

| voice | right | refused (ask again) | wrong decision |
|---|---|---|---|
| tts | 19/20 | 1 | 0 |
| tts-hard | 19/20 | 1 | 0 |

tts = a Windows voice reading the questions (clean, no accent: an easy best case).
tts-hard = faster speech (230 words/min), each installed Windows voice in turn, and background hiss at 10 dB SNR. Still synthetic: not a person.
mic = a person reading them into a laptop microphone.
'wrong decision' is the case that matters most: the answer would be about another day or agent.
