# The release's processor's reading of each clip, and of a chat that carries it, beside the engine's (`glyd-engine towercheck DIR CLIP.wav --samples=1
# --out OUT`). transformers 5.18.0 has no class of Muse Spark's processor, so its steps are taken from 5.18.0's own parts as MuseSparkProcessor uses them:
# the release's tokenizer and chat template (`apply_chat_template`, `current_date` 2026-12-11), the feature extractor's padding (5.18.0's
# `SequenceFeatureExtractor.pad` with the release's processor_config.json: zeros on the right to a multiple of `samples_per_token`, a mask of the samples),
# and the processor's place of a clip (`replace_audio_token`: `<|soft_audio_start|>`, ceil(samples / samples_per_token) `<|audio|>`, `<|soft_audio_end|>`).
# A WAV of 16-bit PCM is read as soundfile reads it (each sample over 32,768, float32) and its channels averaged as librosa's to_mono (numpy's mean, float32).
# The processor takes 24 kHz alone: a clip at another rate is resampled first, here by torchaudio's resample with its defaults (vLLM's resampler), which the
# engine's is set beside (not to the bit: torch's convolution sums in its own order).
# usage: processor_ref.py RELEASE_DIR ENGINE_OUT CLIP.wav...
import json, sys, wave
import numpy as np
import torch, torchaudio
from transformers import AutoTokenizer
from transformers import BatchFeature
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor


class Extractor(SequenceFeatureExtractor):
    # (the release's extractor's names of its inputs: its one class attribute that the padding reads)
    model_input_names = ["input_values", "input_values_mask"]


rel, out, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
tok = AutoTokenizer.from_pretrained(rel)
fe_cfg = json.load(open(f"{rel}/processor_config.json"))["feature_extractor"]
fe = Extractor(feature_size=fe_cfg["feature_size"], sampling_rate=fe_cfg["sampling_rate"], padding_value=fe_cfg["padding_value"],
                              padding_side=fe_cfg["padding_side"], return_attention_mask=True)
per, rate = fe_cfg["samples_per_token"], fe_cfg["sampling_rate"]
fails = 0
for clip in clips:
    name = clip.rsplit("/", 1)[-1][:-4]
    w = wave.open(clip)
    assert w.getsampwidth() == 2
    ch, sr = w.getnchannels(), w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / np.float32(32768.0)
    x = x.reshape(-1, ch).T.mean(axis=0, dtype=np.float32) if ch > 1 else x
    if sr != rate:
        x = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, rate).numpy()
    padded = fe.pad(BatchFeature({"input_values": [x]}), padding="longest", pad_to_multiple_of=per, return_attention_mask=True)
    iv = np.asarray(padded["input_values"][0], dtype=np.float32)
    n = -(-int(np.asarray(padded["attention_mask"][0]).sum()) // per)
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "What is said in this clip?"}]}]
    rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, current_date="2026-12-11")
    text = rendered.replace("<|audio|>", "<|soft_audio_start|>" + "<|audio|>" * n + "<|soft_audio_end|>", 1)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    g = json.load(open(f"{out}/{name}.json"))
    gf = np.fromfile(f"{out}/{name}.samples.f32", dtype="<f4")
    gb = np.fromfile(f"{out}/{name}.samples.bf16", dtype="<u2")
    pb = torch.from_numpy(iv).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    same_ids = g["ids"] == ids
    line = f"{name}: {ch} channel(s) at {sr}: {len(iv)} samples, {n} tokens (engine {g['tokens']}); prompt ids {len(ids)} (engine {len(g['ids'])}), the same: {same_ids}"
    if sr == rate:
        f_same, b_same = int((gf.view(np.uint32) == iv.view(np.uint32)).sum()), int((gb == pb).sum())
        ok = same_ids and len(gf) == len(iv) and f_same == len(iv) and b_same == len(iv)
        line += f"; samples the same bits in f32 {f_same} of {len(iv)}, in bf16 {b_same} of {len(iv)}"
    else:
        d = np.abs(gf.astype(np.float64) - iv.astype(np.float64)) if len(gf) == len(iv) else np.array([np.inf])
        ok = same_ids and len(gf) == len(iv) and d.max() < 1e-5
        line += f"; resampled beside torchaudio: largest difference {d.max():.2e}, mean {d.mean():.2e}; bf16 the same bits {int((gb == pb).sum())} of {len(iv)}"
    fails += not ok
    print(("PASS " if ok else "FAIL ") + line)
    print(f"  the template's text (before the clip's place is made long) is the engine's: {g['text'] == rendered}")
print("all passed" if fails == 0 else f"{fails} failed")
sys.exit(fails)
