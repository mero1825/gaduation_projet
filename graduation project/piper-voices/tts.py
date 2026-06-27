import subprocess
import re
import wave
import os
import tempfile
import sounddevice as sd
import numpy as np

# ── Paths ────────────────────────────────────────────────────
_DIR        = os.path.dirname(os.path.abspath(__file__))
PIPER_EXE   = r"D:\graduation project\piper-bin\piper\piper.exe"
ESPEAK_DATA = r"D:\graduation project\piper-bin\piper\espeak-ng-data"

ENGLISH_MODEL = os.path.join(_DIR, "en_US-amy-medium.onnx")
ARABIC_MODEL  = os.path.join(_DIR, "ar_JO-kareem-medium.onnx")


def _split_segments(text):
    """Split text into [(lang, chunk), ...] preserving order."""
    segments = []
    # Tag every character as 'ar', 'en', or None (punctuation/spaces)
    tags = []
    for ch in text:
        if re.match(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', ch):
            tags.append('ar')
        elif re.match(r'[a-zA-Z0-9]', ch):
            tags.append('en')
        else:
            tags.append(None)  # space / punctuation — belongs to previous segment

    # Assign neutral chars to the nearest preceding typed char
    resolved = list(tags)
    last_lang = 'en'
    for i, t in enumerate(tags):
        if t is not None:
            last_lang = t
        resolved[i] = last_lang

    # Group into runs
    if not text:
        return []
    cur_lang  = resolved[0]
    cur_chunk = text[0]
    for ch, lang in zip(text[1:], resolved[1:]):
        if lang == cur_lang:
            cur_chunk += ch
        else:
            stripped = cur_chunk.strip()
            if stripped:
                segments.append((cur_lang, stripped))
            cur_lang  = lang
            cur_chunk = ch
    stripped = cur_chunk.strip()
    if stripped:
        segments.append((cur_lang, stripped))
    return segments


def _synthesize(text, model):
    """Run Piper on *text* with *model*, return (sample_rate, np.int16 array) or None."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as txt_tmp:
        txt_tmp.write(text)
        txt_path = txt_tmp.name

    cmd = [
        PIPER_EXE,
        "--model",       model,
        "--output_file", tmp_path,
        "--espeak_data", ESPEAK_DATA,
    ]

    with open(txt_path, "rb") as txt_file:
        proc = subprocess.Popen(cmd, stdin=txt_file, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _, stderr = proc.communicate()

    os.remove(txt_path)

    if proc.returncode != 0 or not os.path.exists(tmp_path) or not os.path.getsize(tmp_path):
        print(f"[PIPER ERROR] {stderr.decode('utf-8', errors='replace')}")
        os.remove(tmp_path)
        return None

    with wave.open(tmp_path, "rb") as wf:
        sample_rate = wf.getframerate()
        audio_data  = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    os.remove(tmp_path)
    return sample_rate, audio_data


def speak(text):
    """Speak text using standalone Piper binary, handling mixed Arabic/English."""
    segments = _split_segments(text)
    if not segments:
        return

    chunks     = []
    sample_rate = None

    for lang, chunk in segments:
        model  = ARABIC_MODEL if lang == "ar" else ENGLISH_MODEL
        result = _synthesize(chunk, model)
        if result is None:
            continue
        sr, audio = result
        if sample_rate is None:
            sample_rate = sr
        # Resample naively if models happen to differ (both amy & kareem are 22050 Hz)
        chunks.append(audio)

    if not chunks or sample_rate is None:
        return

    audio_data = np.concatenate(chunks)
    sd.play(audio_data, samplerate=sample_rate)
    sd.wait()


# ---- Test it ----
if __name__ == "__main__":
    # print("Testing English...")
    # speak("Stairs ahead, be careful")

    # print("Testing Arabic...")
    # speak("احذر سلالم أمامك")

    #print("Testing mixed...")
    speak("nour galal is very sexy بنت جميله عايزه تتاكل")

    print("Done.")
