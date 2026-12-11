# The clips of this record, as WAV files of 16-bit PCM: two at the tower's 24 kHz (a rising tone, mono, 1.3 s; a chord on the left and a sweep with a
# little noise on the right, 6 s), and two at other rates, which the engine resamples (16 kHz mono, 1 s; 44.1 kHz stereo, 2 s).
import math, random, struct, sys, wave

out = sys.argv[1]
rnd = random.Random(11)


def write(name, rate, channels, n, f):
    with wave.open(f"{out}/{name}.wav", "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, int(32767 * f(i / rate, c, i / n))))) for i in range(n) for c in range(channels)))


write("tone", 24000, 1, 31200, lambda t, c, u: 0.37 * math.sin(2 * math.pi * (200 + 600 * u) * t))
write("stereo", 24000, 2, 144000, lambda t, c, u: (0.2 * (math.sin(2 * math.pi * 220 * t) + math.sin(2 * math.pi * 277 * t) + math.sin(2 * math.pi * 330 * t)))
      if c == 0 else 0.5 * math.sin(2 * math.pi * (100 + 3000 * u) * t) + 0.05 * (rnd.random() - 0.5))
write("low", 16000, 1, 16000, lambda t, c, u: 0.5 * math.sin(2 * math.pi * 440 * t) * (1 - u))
write("cd", 44100, 2, 88200, lambda t, c, u: 0.4 * math.sin(2 * math.pi * (523 if c == 0 else 659) * t) + 0.1 * math.sin(2 * math.pi * 9000 * t))
