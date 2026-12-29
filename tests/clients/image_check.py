#!/usr/bin/env python3
"""Images through `glyd serve` on the small random models that read them (`glyd-engine logitsmodel lfm3-vl|granite-vision|docling-vl|cosmos-vl|inkling2-vl|step5-vl|dots-vl|kimi-vl|minimax-vl|unlimited-vl|unlimited2-vl|minicpm-v|minicpm-ocr|glm-vl|north|muse|muse-glimmer|hy4-vl|mistral-vl|nemotron-vl DIR --servable`), and the
refusal of an image by a model that reads text alone; clips of audio on the one whose family reads them too (Muse Spark's). The models' words are random
characters: what is checked is what a client can rely on whatever the weights write. Each picture and clip is made here and sent as base64 or a data:
URL, so nothing is fetched.

    image_check.py make DIR         the pictures as PNG files in DIR (for `glyd-engine towercheck`), and clips as WAV files (tone.wav at 24 kHz and low.wav at
                                    16 kHz, for an audio tower)
    image_check.py see URL DIR      a served model that reads images, DIR its directory: an image's place in the prompt is as many tokens as its size
                                    and the model's settings make it (worked out here from config.json and processor_config.json, apart from the
                                    engine), the usage counts them, the same request twice is the same reply, two images and an image in a later
                                    turn are answered, and the Anthropic image block and Ollama's `images` reach the same prompt; where its config has an
                                    audio tower, the clips (`hear`): a clip's place is its tokens between its two marks, as many as its samples at 24 kHz
                                    over a token's (a clip at 16 kHz and one at 44.1 kHz in two channels resampled first), the same clip twice the same
                                    reply and another clip another, two clips and an image in one message, `audio_url`, a stream, Ollama's `images`
                                    carrying a clip, and what is not read (MP3, bytes that are no WAV, a clip past 60 s, a system message's) refused in words
    image_check.py see URL DIR deaf  the same on a device that reads no clips: one is refused in words
    image_check.py text URL         a served model that reads text alone: an image and a clip are refused in words on every API
    image_check.py exact URL DIR [deaf]   a model that reads images served with --exact-replies: requests with an image, two images, an image in a later turn, a
                                    clip where it reads them, and text alone, each the same tokens and log-probabilities by itself, beside all the
                                    others, arriving while others are answered, and asked again

The standard library alone. Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import base64
import itertools
import json
import math
import struct
import sys
import traceback
import urllib.error
import urllib.request
import wave
import zlib
from fractions import Fraction

# (width, height): a wide picture and a tall one, neither side a whole number of blocks or tiles, so every reader resizes them; one of the wide
# one's size with other colours; and a large one, which a reader of slices cuts into a thumbnail and slices
SIZES = {"wide": (320, 230), "tall": (150, 420), "other": (320, 230), "large": (720, 400)}
failures = []


def png(w, h, dark=False):
    """A red disc, a blue square and a green triangle on a pale ground with a grey ramp along its foot (`dark`: every colour its opposite)."""
    k = min(w, h) / 375
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            px = (244, 240, 230)
            if y >= h - 45 * k:
                g = x * 255 // (w - 1)
                px = (g, g, g)
            elif (x - w * 0.25) ** 2 + (y - h * 0.3) ** 2 <= (70 * k) ** 2:
                px = (214, 40, 40)
            elif w * 0.5 <= x < w * 0.5 + 120 * k and h * 0.15 <= y < h * 0.15 + 120 * k:
                px = (38, 70, 200)
            elif h * 0.55 <= y < h * 0.85 and abs(x - w * 0.7) <= (y - h * 0.55) * 0.5:
                px = (40, 160, 70)
            row += bytes(255 - v for v in px) if dark else bytes(px)
        rows.append(bytes(row))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")


PICTURES = {name: png(*size, dark=name == "other") for name, size in SIZES.items()}

# (rate, channels, frames): a rising tone at the tower's 24 kHz, not a whole number of tokens; the same length of another sound; a clip at 16 kHz and one
# at 44.1 kHz in two channels, which the server resamples; and a clip past the 60 s a clip may be (8 kHz, 8 bits: small)
CLIPS = {"tone": (24000, 1, 31200), "hum": (24000, 1, 31200), "low": (16000, 1, 16000), "wide": (44100, 2, 22050), "long": (8000, 1, 8000 * 61)}


def wav(name):
    """A clip as a WAV file of 16-bit PCM (8-bit for the long one): a rising tone, a hum of two low tones with a little noise, each channel its own."""
    import io
    import random

    rate, channels, n = CLIPS[name]
    rnd = random.Random(7)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(1 if name == "long" else 2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            t = i / rate
            for c in range(channels):
                if name == "hum":
                    v = 0.3 * math.sin(2 * math.pi * 110 * t) + 0.2 * math.sin(2 * math.pi * 165 * t) + 0.05 * (rnd.random() - 0.5)
                else:
                    v = 0.4 * math.sin(2 * math.pi * (200 + 600 * i / n + 50 * c) * t)
                frames += bytes([int(128 + 100 * v)]) if name == "long" else struct.pack("<h", int(30000 * v))
        w.writeframes(bytes(frames))
    return out.getvalue()


def wav_b64(name):
    return base64.b64encode(wav(name)).decode()


def b64(name):
    return base64.b64encode(PICTURES[name]).decode()


def data_url(name):
    return "data:image/png;base64," + b64(name)


class Settings:
    """What an image is in the text, from the model's own files: its token and how many of them a picture of a size is."""

    def __init__(self, directory):
        config = json.load(open(f"{directory}/config.json"))
        tower = config["vision_config"]
        # (Unlimited OCR's two towers each say their own: no use is made of one here)
        self.patch = tower["native_patch_size"] if tower.get("model_type") == "inkling2_vision" else tower.get("patch_size")
        self.marks = lambda w, h: 0
        # (the marks a picture's own grid adds to the prompt, beside its tokens: Pixtral's, a row's end each)
        self.row_marks = lambda w, h: 0
        # (a page read by two routes: its tokens by the coarse one and by the fine one)
        self.routes = None
        # (a picture's tokens beside another picture in its prompt, where that is another count)
        self.among = None
        # (whether each picture is a page behind a marker of its own, `<PAGE>`)
        self.paged = config.get("model_type") == "unlimited-ocr"
        if config.get("model_type") in ("unlimited_ocr", "unlimited-ocr"):
            # (Unlimited OCR's processor: a picture past 640 pixels a side as the grid of crops nearest its shape, a token a block of 4 x 4 patches and one a
            # line of the grid's; then the whole picture in a square, 16 lines of 16 tokens and one, and a last one. Beside another picture: no crops, but in
            # the second release, whose pictures are each a page of its own crops, half as many at the most)
            self.image_token = (config["sparse_attention_config"] if self.paged else config)["image_token_id"]
            whole, most = 16 * 17 + 1, 16 if self.paged else 32
            self.tokens = lambda w, h: (lambda r, c: (10 * r * (10 * c + 1) if r else 0) + whole)(*self.cut(w, h, most))
            if self.paged:
                self.marks = lambda w, h: 1
            else:
                self.among = lambda w, h: whole
            return
        if config.get("model_type") in ("minicpmv4_7", "minicpm_ocr"):
            # (a thumbnail and slices, MiniCPM-V's processor's arithmetic: its settings in preprocessor_config.json, the class's 448 a side; a token a
            # block of 4 x 4 patches in the "16x" mode (MiniCPM-V's), of 2 x 2 in the "4x" mode (MiniCPM-OCR's))
            pre = json.load(open(f"{directory}/preprocessor_config.json"))
            self.image_token = config["image_token_id"]
            cell = 2 if pre.get("downsample_mode", config.get("downsample_mode", "16x")) == "4x" else 4
            self.scale, self.most, self.block = pre.get("scale_resolution", 448), pre.get("max_slice_nums", 9), self.patch * cell
            self.tokens = lambda w, h: sum(a * b for a, b in self.crops(w, h)) // (self.patch * self.patch * cell * cell)
            # (the marks beside its tokens: its number in the prompt, the thumbnail's two, a slice's two, a newline between rows of slices)
            self.marks = lambda w, h: 5 + 2 * (len(self.crops(w, h)) - 1) + max(0, self.grid(w, h)[0] - 1)
            return
        if config.get("model_type") == "step5_vl":
            # (Step 5's processor: crops of one window each where the picture is large or long enough, then the whole picture; a square of pixels is a
            # token a block of 4 x 4 patches; each square between two marks, one more after each row of crops but the last)
            self.image_token = config["image_token_id"]
            self.whole, self.side = tower["image_size"], math.isqrt(config["patch_token_len"]) * 4 * self.patch
            self.tokens = lambda w, h: (lambda r, c: r * c * config["patch_token_len"])(*self.windows(w, h)) + config["image_token_len"]
            self.marks = lambda w, h: (lambda r, c: 2 * r * c + 2 + max(0, r - 1))(*self.windows(w, h))
            self.row_marks = self.marks
            return
        ip = json.load(open(f"{directory}/processor_config.json"))["image_processor"]
        # (dots3.note's processor keeps its image settings a level down)
        ip = ip.get("vision_config", ip)
        if config.get("model_type") in ("kimi_k3", "kimi_k31"):
            # (Kimi's processor: the picture as it is, padded to whole blocks of patches, a token each; shrunk only past its limits, which none of the
            # pictures here is. Its size is written before its tokens, `image WxH`, a token a character here, among three marks)
            self.image_token = config["media_placeholder_token_id"]
            self.block = self.patch * ip["media_proc_cfg"]["merge_kernel_size"]
            self.tokens = lambda w, h: math.ceil(w / self.block) * math.ceil(h / self.block)
            self.marks = lambda w, h: 3 + len(f"image {w}x{h}")
            self.row_marks = self.marks
            return
        if config.get("model_type") == "minimax_m3_vl":
            # (MiniMax's processor: the picture resized whole to blocks of patches within the class's bounds, which its settings leave unsaid; two marks
            # beside its tokens)
            self.image_token = config["image_token_index"]
            self.block = self.patch * ip["img_token_compression_config"]["spatial_merge_size"]
            self.low, self.high = 4 * 28 * 28, ip.get("max_pixels", 451584)
            self.tokens = self.whole
            self.marks = lambda w, h: 2
            return
        if tower.get("model_type") == "inkling2_vision":
            # (Inkling 2's processor: the picture as it is, padded to whole squares, a token each; the template writes an image part as a turn of its own,
            # three marks beside its tokens. None of the pictures here is past the server's 1,048,576 pixels, where it is shrunk)
            self.image_token = config["image_token_id"]
            self.block = self.patch * tower["adapter_merge_size"]
            self.tokens = lambda w, h: math.ceil(w / self.block) * math.ceil(h / self.block)
            self.marks = lambda w, h: 3
            return
        if config.get("model_type") == "granite_docling":
            # (Granite Docling's processor: the grid of tiles nearest the page's shape, and the whole page as a tile where the grid is more than one; a
            # tile is its two marks and its tokens, a block of patches each by the coarse route, a quarter of one by the fine; a newline a row of tiles
            # and a mark after the last tile)
            self.image_token = config["image_token_id"]
            self.side, self.most = ip["size"]["height"], ip["max_patches"]
            self.dense = [ip[k] for k in ("dense_max_patches", "dense_max_scale", "dense_min_aspect", "dense_max_aspect")]
            per = self.side // self.patch // tower["scale_factor"]
            tiles = lambda w, h: (lambda r, c: r * c + (r * c > 1))(*self.page(w, h))
            self.routes = lambda w, h: [tiles(w, h) * per * per, tiles(w, h) * 4 * per * per]
            self.tokens = lambda w, h: self.routes(w, h)[0]
            self.marks = lambda w, h: 2 * tiles(w, h) + self.page(w, h)[0] + (tiles(w, h) > 1)
            self.row_marks = self.marks
            return
        if config.get("model_type") == "mistral_large4":
            # (Pixtral's processor: the longest side at most its longest edge, lowered to the side of the server's 1,048,576 pixels, each side up to whole
            # blocks; a row of blocks' tokens then a mark, the break's or the last row's end)
            self.image_token = config["image_token_index"]
            self.block = self.patch * config.get("spatial_merge_size", 2)
            self.longest = min(ip["size"]["longest_edge"], math.isqrt(1 << 20))
            self.tokens = lambda w, h: self.pixtral(w, h)[0] * self.pixtral(w, h)[1]
            self.marks = lambda w, h: self.pixtral(w, h)[0]
            self.row_marks = self.marks
            return
        if config.get("model_type") == "glm5_next":
            # (GLM-5.3's processor: its smart_resize canvas of whole blocks within its least and most tokens, the most lowered to the server's 1,048,576
            # pixels; a token a block, the marks around them the chat template's)
            self.image_token = config["image_token_id"]
            self.block = self.patch * ip.get("merge_size", 2)
            self.frames = ip.get("temporal_patch_size", 2)
            self.least = ip.get("min_image_tokens", 16)
            self.most = min(ip.get("max_image_tokens", 8000), (1 << 20) // (self.block * self.block))
            self.least = min(self.least, self.most)
            self.tokens = lambda w, h: (lambda c: (c[0] // self.block) * (c[1] // self.block))(self.glm_canvas(w, h))
            return
        if config.get("model_type") == "nemotron_h_omni":
            # (Nemotron 3.5's processor: the picture's grid of patches near its own within the least and most count of patches, the most lowered to the
            # server's 1,048,576 pixels, each side whole blocks of 2 x 2; its tokens a block each between two marks)
            self.image_token = config["img_context_token_id"]
            self.least, self.most = ip["min_num_patches"], min(ip["max_num_patches"], (1 << 20) // (self.patch * self.patch))
            self.least = min(self.least, self.most)
            self.tokens = lambda w, h: self.grid_of(w, h)[0] * self.grid_of(w, h)[1] // 4
            self.marks = lambda w, h: 2
            return
        if config.get("model_type") in ("muse_spark", "muse_glimmer"):
            # (Muse Spark's processor, which is Muse Glimmer's: the image resized whole to the grid of blocks of 2 x 2 patches nearest its shape within its count of tokens, the
            # count lowered to the server's 1,048,576 pixels; its tokens between two marks)
            self.image_token = config["image_token_id"]
            self.block = self.patch * ip.get("merge_size", 2)
            self.most = min(ip.get("max_image_tokens", 4096), (1 << 20) // (self.block * self.block))
            self.tokens = self.counted
            self.marks = lambda w, h: 2
            return
        if "image_grid_pinpoints" in ip:
            # (tiles: the base tile and a grid of tiles, the LLaVA-NeXT processor's arithmetic)
            self.image_token = config["image_token_index"]
            self.side = ip["size"]["height"]
            self.grids = [tuple(g) for g in ip["image_grid_pinpoints"]]
            self.per = int(Fraction(config["downsample_rate"]) * (self.side // self.patch))
            self.tokens = self.tiles
        else:
            # (the whole image resized to whole blocks of patches within the processor's bounds, the top lowered to the server's 1,048,576 pixels)
            self.image_token = config["image_token_id"]
            self.block = self.patch * ip["merge_size"]
            # (Ling 3's processor says its bounds as least and most pixels, not a size's edges)
            low, high = (ip["min_pixels"], ip["max_pixels"]) if "min_pixels" in ip else (ip["size"]["shortest_edge"], ip["size"]["longest_edge"])
            self.low, self.high = low, min(high, 1 << 20)
            self.tokens = self.whole
            if config.get("model_type") == "hy_v4_vl":
                # (Hy4's: each row of blocks ends with a token of its own, the merger's line end)
                self.tokens = self.lines

    def page(self, w, h):
        """Granite Docling's processor's grid of a page (rows, columns): more tiles for a wide page whose plain grid is narrower than a share of its width."""
        def nearest(most):
            grids = sorted({(c, r) for c in range(1, 17) for r in range(1, 17) if c * r <= most}, key=lambda g: g[0] * g[1])
            best, off = (1, 1), math.inf
            for c, r in grids:
                d = abs(w / h - c / r)
                if d < off or (d == off and w * h > 0.5 * self.side * self.side * c * r):
                    best, off = (r, c), d
            return best
        more, scale, low, high = self.dense
        plain = nearest(self.most)
        return nearest(more) if low < w / h <= high and plain[1] * self.side / w < scale else plain

    def cut(self, w, h, most):
        """Unlimited OCR's processor's grid of at most `most` crops (rows, columns): none for a picture within a crop's side."""
        if w <= 640 and h <= 640:
            return 0, 0
        grids = sorted({(c, r) for c in range(1, most + 1) for r in range(1, most + 1) if 2 <= c * r <= most}, key=lambda g: g[0] * g[1])
        best, off = (1, 1), math.inf
        for c, r in grids:
            d = abs(w / h - c / r)
            if d < off or (d == off and w * h > 0.5 * 640 * 640 * c * r):
                best, off = (r, c), d
        return best

    def windows(self, w, h):
        """Step 5's processor's grid of crops (rows, columns): none for a picture under the overview's side and not long."""
        if min(w, h) < 32 and (w / h > 4 or w / h < 0.25):
            w = h = max(w, h)
        if max(w, h) > 3024:
            by = 3024 / max(w, h)
            w, h = int(w * by), int(h * by)
        long, short = max(w, h), min(w, h)
        if long < self.whole:
            size = short if long / short > 1.5 else 0
        else:
            size = min(short, self.side) if long / short > 4 else self.side
        if not size:
            return 0, 0
        count = lambda v: 1 if v < size else v // size + (v / size - v // size > 0.2)
        return count(h), count(w)

    def glm_canvas(self, w, h):
        """GLM-5.3's processor's canvas (its smart_resize: num_frames and temporal_factor the patch's frames, factor a block's side)."""
        f, b = self.frames, self.block
        lo, hi = self.least * f * b * b, self.most * f * b * b
        align = lambda v: -(-v // b) * b
        ah, aw = align(h), align(w)
        if f * ah * aw < lo:
            scale = math.sqrt(lo / (f * h * w))
            ah, aw = align(max(1, math.ceil(h * scale))), align(max(1, math.ceil(w * scale)))
        if f * ah * aw > hi:
            low, high, best = 1, h, (b, b)
            while low <= high:
                ch = (low + high) // 2
                cw = max(1, math.floor(w * ch / h))
                th, tw = align(ch), align(cw)
                if f * th * tw <= hi:
                    best, low = (th, tw), ch + 1
                else:
                    high = ch - 1
            ah, aw = best
        return ah, aw

    def grid_of(self, w, h):
        """Nemotron 3.5's processor's grid of patches (its `_compute_target_patches`, blocks of 2 x 2)."""
        ch, cw = round(h / self.patch + 0.5), round(w / self.patch + 0.5)
        factor = min(math.sqrt(self.most / (ch * cw)), 1.0)
        th, tw = math.floor(factor * ch), math.floor(factor * cw)
        if self.most > self.least and th * tw < self.least:
            up = math.sqrt(self.least / (th * tw))
            th, tw = math.ceil(up * th), math.ceil(up * tw)
        if th % 2:
            th = th + 1 if (th + 1) * tw <= self.most else max(2, th - 1)
        if tw % 2:
            tw = tw + 1 if th * (tw + 1) <= self.most else max(2, tw - 1)
        return th, tw

    def pixtral(self, w, h):
        """Pixtral's processor's rows and columns of blocks: both sides divided by the larger of each over the longest side and floored where that is past 1."""
        ratio = max(h / self.longest, w / self.longest)
        if ratio > 1:
            h, w = int(math.floor(h / ratio)), int(math.floor(w / ratio))
        return (h - 1) // self.block + 1, (w - 1) // self.block + 1

    def whole(self, w, h):
        f = self.block
        hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
        if hb * wb > self.high:
            beta = math.sqrt(h * w / self.high)
            hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
        elif hb * wb < self.low:
            beta = math.sqrt(self.low / (h * w))
            hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
        return (hb // f) * (wb // f)

    def lines(self, w, h):
        """`whole`'s grid of blocks, a token more a row (Hy4's line ends)."""
        f = self.block
        hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
        if hb * wb > self.high:
            beta = math.sqrt(h * w / self.high)
            hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
        elif hb * wb < self.low:
            beta = math.sqrt(self.low / (h * w))
            hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
        return (hb // f) * (wb // f + 1)

    def counted(self, w, h):
        """Muse Glimmer's processor's smart_resize: the candidates in the order of Python's set of them, the first nearest the picture's shape."""
        ih, iw = h / self.block, w / self.block
        ratio = iw / ih if ih > 0 else 1.0
        if ih * iw > self.most:
            ih = (self.most / ratio) ** 0.5
            iw = ih * ratio
        pairs = set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)]))
        found = [(a, b) for a, b in pairs if a >= 1 and b >= 1 and a * b <= self.most]
        if not found:
            found = [(max(1, round(ih)), max(1, round(iw)))]
        a, b = min(found, key=lambda g: abs(g[0] / g[1] - h / w))
        return a * b

    def grid(self, w, h):
        multiple = min(math.ceil(w * h / (self.scale * self.scale)), self.most)
        if multiple <= 1:
            return (0, 0)
        best, least = (1, 1), math.inf
        for n in (multiple - 1, multiple, multiple + 1):
            if n == 1 or n > self.most:
                continue
            for rows in range(1, n + 1):
                if n % rows == 0:
                    e = abs(math.log(w / h) - math.log((n // rows) / rows))
                    if e < least or (e == least and rows > best[0]):
                        best, least = (rows, n // rows), e
        return best

    def resized(self, h, w, upscale):
        def divide(x):
            return max(round(x / self.block) * self.block, self.block)
        if h * w > self.scale * self.scale or upscale:
            shape = w / h
            h = int(self.scale / math.sqrt(shape))
            w = int(h * shape)
        return divide(h), divide(w)

    def crops(self, w, h):
        """Each crop's (height, width) in pixels: the thumbnail, then the slices."""
        rows, cols = self.grid(w, h)
        out = [self.resized(h, w, rows == 0)]
        if rows:
            rh, rw = max(round(h / rows) * rows, rows), max(round(w / cols) * cols, cols)
            sh, sw = self.resized(rh / rows, rw / cols, True)
            out += [(sh, sw)] * (rows * cols)
        return out

    def tiles(self, w, h):
        best, most, least = None, 0, None
        for gh, gw in self.grids:
            scale = min(gw / w, gh / h)
            kept = min(int(w * scale) * int(h * scale), w * h)
            over = gh * gw - kept
            if kept > most or (kept == most and over < least):
                best, most, least = (gh, gw), kept, over
        rows, cols = best[0] // self.side * self.per, best[1] // self.side * self.per
        # (the padding of the side the picture does not fill, cut off both ends alike)
        if w / h > cols / rows:
            pad = (rows - int(round(h * (cols / w), 7))) // 2
            rows -= 2 * pad
        else:
            pad = (cols - int(round(w * (rows / h), 7))) // 2
            cols -= 2 * pad
        return self.per * self.per + rows * (cols + 1)


# (more ways to ask of the same picture or clip, for `twice`)
OTHER_WORDS = ("Say what this is.", "What do you make of it?", "Tell me more about this.", "Is there anything in it?", "Name one thing here.", "What comes first?")


def twice(said_of):
    """What `said_of(salt)` says (its tokens first, their log-probabilities last) of one request read whole twice, each time under a cache salt of its own: the same reply, the log-probabilities apart.
    Asked once more under the second salt, most of the prompt comes from the prefix cache and its last tokens are read by themselves, by the kernels for few rows, whose sums are added in another order. These
    small random models hold every token about as likely as the next, so the words may be others there, but the first token has to be as likely as it was. Of a model with experts not for every prompt: where two
    experts of a router score the same but for the last bits, the other one is taken and the token's chance moves by a tenth or two (15 of 400 prompts of plain text did so on an RTX 4080 SUPER, and none of 400 of
    a model without experts). So the question is put in `OTHER_WORDS` too, and two of the seven may be such; rows that came back wrong would move them all."""
    said = [said_of("first"), said_of("second")]
    assert said[0][:-1] == said[1][:-1], said
    said.append(said_of("second"))
    off = [abs(said[2][-1][0] - said[1][-1][0])]
    for words in OTHER_WORDS:
        whole, kept = said_of(words, words), said_of(words, words)  # (a salt of its own: read whole, then from the cache)
        off.append(abs(kept[-1][0] - whole[-1][0]))
    assert sum(x >= 0.05 for x in off) <= 2, (off, said)
    return said


def post(url, path, body, headers=None):
    """The status and the reply's JSON (an error's body too)."""
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, {"raw": text}


def served(url):
    """The served model's name."""
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def check(fn):
    try:
        fn()
        print(f"PASS {fn.__name__}")
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()
    return fn


def image_part(name):
    return {"type": "image_url", "image_url": {"url": data_url(name)}}


def text_part(text):
    return {"type": "text", "text": text}


def chat(messages, **more):
    return {"model": "tiny", "messages": messages, "max_tokens": 8, "temperature": 0, **more}


def see(url, directory):
    s = Settings(directory)
    count = {name: s.tokens(*size) for name, size in SIZES.items()}
    beside = {name: s.among(*size) for name, size in SIZES.items()} if s.among else count
    print(f"an image's tokens by its size and the model's settings: {count}")
    one = [{"role": "user", "content": [image_part("wide"), text_part("What is in the picture?")]}]

    def prompt_of(messages, **more):
        """The prompt's tokens as the server counts and lists them, nothing run."""
        status, d = post(url, "/tokenize", {"messages": messages, **more})
        assert status == 200, (status, d)
        return d["tokens"]

    def places(messages):
        return prompt_of(messages).count(s.image_token)

    if s.routes:
        # (each picture's tokens by each route as a request asks for it, against the arithmetic; then the route the model's router picks, which is what the
        # checks below count by: a random router's word is its own)
        for name, size in SIZES.items():
            page = [{"role": "user", "content": [image_part(name), text_part("What is in the picture?")]}]
            by = [prompt_of(page, mm_processor_kwargs={"fine_route": fine}).count(s.image_token) for fine in (False, True)]
            count[name] = places(page)
            ok = by == s.routes(*size) and count[name] in by
            print(f"{'PASS' if ok else 'FAIL'} the_routes_of_a_page: {name}: {by} tokens by its routes, {count[name]} by the router's")
            if not ok:
                failures.append(f"the_routes_of_a_page {name}")

    def ask(messages, **more):
        status, d = post(url, "/v1/chat/completions", chat(messages, **more))
        assert status == 200, (status, d)
        return d

    @check
    def the_model_says_it_reads_images():
        status, d = post(url, "/api/show", {"model": served(url)})
        assert status == 200 and "vision" in d["capabilities"], (status, d)

    @check
    def an_image_is_its_tokens_in_the_prompt():
        tokens = prompt_of(one)
        assert tokens.count(s.image_token) == count["wide"], (tokens.count(s.image_token), count["wide"])
        d = ask(one)
        assert d["usage"]["prompt_tokens"] == len(tokens), (d["usage"], len(tokens))
        # (the same words with no image: the image's tokens fewer, and the marks its place has beside them)
        plain = ask([{"role": "user", "content": [text_part("What is in the picture?")]}])
        more = d["usage"]["prompt_tokens"] - plain["usage"]["prompt_tokens"]
        assert count["wide"] <= more <= count["wide"] + s.marks(*SIZES["wide"]) + 4, (d["usage"], plain["usage"])
        assert d["usage"]["completion_tokens"] >= 1 and d["choices"][0]["finish_reason"] in ("length", "stop"), d

    @check
    def the_same_request_twice_is_the_same_reply():
        # (the tokens themselves: their log-probabilities name each one written)
        def said_of(name, salt, words="What is in the picture?"):
            d = ask([{"role": "user", "content": [image_part(name), text_part(words)]}], logprobs=True, ignore_eos=True, cache_salt=salt)
            written = d["choices"][0]["logprobs"]["content"]
            assert len(written) == 8, d
            return [t["token"] for t in written], d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"], [t["logprob"] for t in written]

        said = twice(lambda *of: said_of("wide", *of))
        # (a picture of the same size and other colours is the same count of tokens and another prompt to the model: its rows reach the text)
        other = said_of("other", "other")
        assert other[2] - said[0][2] == count["other"] - count["wide"] and (other[0], other[3]) != (said[0][0], said[0][3]), (other, said[0])
        # (and another picture in its place is another prompt)
        other = ask([{"role": "user", "content": [image_part("tall"), text_part("What is in the picture?")]}], ignore_eos=True)
        rows = s.row_marks(*SIZES["tall"]) - s.row_marks(*SIZES["wide"])
        assert other["usage"]["prompt_tokens"] - said[0][2] == count["tall"] - count["wide"] + rows, (other["usage"], said[0][2])

    @check
    def a_large_image_is_its_tokens():
        # (a large picture: as many tokens as the arithmetic says, a thumbnail and slices for a reader of slices, and answered)
        messages = [{"role": "user", "content": [image_part("large"), text_part("What is in the picture?")]}]
        assert places(messages) == count["large"], (places(messages), count)
        d = ask(messages)
        assert d["usage"]["prompt_tokens"] == len(prompt_of(messages)) and d["usage"]["completion_tokens"] >= 1, d["usage"]

    @check
    def two_images_in_a_message():
        messages = [{"role": "user", "content": [image_part("wide"), image_part("tall"), text_part("Which is taller?")]}]
        assert places(messages) == beside["wide"] + beside["tall"], (places(messages), beside)
        d = ask(messages)
        assert d["usage"]["prompt_tokens"] == len(prompt_of(messages)) and d["usage"]["completion_tokens"] >= 1, d["usage"]

    @check
    def a_page_is_marked_once():
        # (a marker with no picture behind it beside a picture: refused in words, nothing run)
        if s.paged:
            messages = [{"role": "user", "content": [text_part("<PAGE>What is this?"), image_part("wide")]}]
            status, d = post(url, "/v1/chat/completions", chat(messages))
            assert status == 400 and "<PAGE> marker" in d["error"]["message"], (status, d)

    @check
    def an_image_in_a_later_turn():
        messages = [
            {"role": "user", "content": "Name a colour."},
            {"role": "assistant", "content": "Red."},
            {"role": "user", "content": [text_part("Is it in this picture?"), image_part("tall")]},
        ]
        assert places(messages) == count["tall"], (places(messages), count)
        d = ask(messages)
        assert d["usage"]["prompt_tokens"] == len(prompt_of(messages)) and d["usage"]["completion_tokens"] >= 1, d["usage"]
        # (the conversation goes on: the picture of the turn before is still in the prompt, and a new one beside it)
        messages += [{"role": "assistant", "content": "Yes."}, {"role": "user", "content": [image_part("wide"), text_part("And in this one?")]}]
        assert places(messages) == beside["tall"] + beside["wide"], (places(messages), beside)
        assert ask(messages)["usage"]["prompt_tokens"] == len(prompt_of(messages))

    @check
    def a_stream_with_an_image():
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(chat(one, stream=True, stream_options={"include_usage": True})).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            lines = [line.decode().strip() for line in r]
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]
        usage = [e["usage"] for e in events if e.get("usage")]
        assert lines[-2:] and "data: [DONE]" in lines and usage and usage[-1]["prompt_tokens"] == len(prompt_of(one)), (usage, lines[-3:])

    @check
    def the_anthropic_image_block():
        body = {
            "model": "tiny",
            "max_tokens": 8,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64("wide")}},
                        {"type": "text", "text": "What is in the picture?"},
                    ],
                }
            ],
        }
        status, d = post(url, "/v1/messages", body, {"anthropic-version": "2023-06-01", "x-api-key": "none"})
        assert status == 200 and d["type"] == "message", (status, d)
        # (the prompt is the OpenAI request's of the same parts with the thinking off, as a Messages request that asks for none has it)
        same = prompt_of(one, chat_template_kwargs={"enable_thinking": False})
        assert same.count(s.image_token) == count["wide"] and d["usage"]["input_tokens"] == len(same), (d["usage"], len(same))
        status, n = post(url, "/v1/messages/count_tokens", {k: v for k, v in body.items() if k != "max_tokens"}, {"anthropic-version": "2023-06-01"})
        assert status == 200 and n["input_tokens"] == d["usage"]["input_tokens"], (status, n, d["usage"])

    @check
    def ollamas_images():
        # (the library sends base64 with no data: prefix; the image's place follows the message's text)
        same = [{"role": "user", "content": [text_part("What is in the picture?"), image_part("wide")]}]
        body = {"model": "tiny", "stream": False, "options": {"num_predict": 8, "temperature": 0}}
        status, d = post(url, "/api/chat", {**body, "messages": [{"role": "user", "content": "What is in the picture?", "images": [b64("wide")]}]})
        assert status == 200 and d["done"] and d["eval_count"] >= 1, (status, d)
        assert d["prompt_eval_count"] == len(prompt_of(same)), (d["prompt_eval_count"], len(prompt_of(same)))
        status, d = post(url, "/api/generate", {**body, "prompt": "What is in the picture?", "images": [b64("wide"), b64("tall")]})
        assert status == 200 and d["done"] and d["eval_count"] >= 1, (status, d)
        both = [{"role": "user", "content": [text_part("What is in the picture?"), image_part("wide"), image_part("tall")]}]
        assert d["prompt_eval_count"] == len(prompt_of(both)), (d["prompt_eval_count"], len(prompt_of(both)))

    @check
    def a_pages_route_is_the_requests_where_it_says_one():
        # (a reply by each route, its prompt as long as that route's tokens; another model than one of pages refuses the word)
        for fine in (False, True):
            status, d = post(url, "/v1/chat/completions", chat(one, mm_processor_kwargs={"fine_route": fine}))
            if s.routes:
                want = len(prompt_of(one, mm_processor_kwargs={"fine_route": fine}))
                assert status == 200 and d["usage"]["prompt_tokens"] == want and d["usage"]["completion_tokens"] >= 1, (status, d, want)
            else:
                assert status == 400 and "two routes" in d["error"]["message"], (status, d)

    @check
    def bytes_that_are_no_image_are_refused_in_words():
        bad = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"not a picture").decode()}}]}]
        status, d = post(url, "/v1/chat/completions", chat(bad))
        assert status == 400 and d["error"]["message"], (status, d)
        # (a system message carries none, as vLLM has it)
        status, d = post(url, "/v1/chat/completions", chat([{"role": "system", "content": [image_part("wide")]}, {"role": "user", "content": "hi"}]))
        assert status == 400 and "System message cannot contain images" in d["error"]["message"], (status, d)
        # (and the server goes on answering)
        assert ask(one)["usage"]["prompt_tokens"] == len(prompt_of(one))


def deaf(url, _directory):
    """A server that reads a model's images and not its clips (a Mac's GPU): a clip is refused in words, and the server goes on."""

    @check
    def a_clip_is_refused_in_words():
        clip = {"type": "input_audio", "input_audio": {"data": wav_b64("low"), "format": "wav"}}
        status, d = post(url, "/v1/chat/completions", chat([{"role": "user", "content": [text_part("abc abc"), clip]}]))
        assert status == 400 and "audio" in d["error"]["message"], (status, d)
        status, d = post(url, "/v1/chat/completions", chat([{"role": "user", "content": "abc abc"}]))
        assert status == 200, (status, d)


def hear(url, directory):
    config = json.load(open(f"{directory}/config.json"))
    added = {t["content"]: t["id"] for t in json.load(open(f"{directory}/tokenizer.json"))["added_tokens"]}
    audio, start, end = config["audio_token_id"], added["<|soft_audio_start|>"], added["<|soft_audio_end|>"]
    per = math.prod(config["audio_config"]["patch_sizes"])
    # (a clip's tokens: its samples at the tower's 24 kHz, ceil(frames x 24,000 / rate), over a token's samples, rounded up: the processor's arithmetic)
    count = {name: math.ceil(math.ceil(frames * 24000 / rate) / per) for name, (rate, _, frames) in CLIPS.items()}
    print(f"a clip's tokens by its length and rate: {count}")

    def clip_part(name, how="input_audio"):
        if how == "audio_url":
            return {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + wav_b64(name)}}
        return {"type": "input_audio", "input_audio": {"data": wav_b64(name), "format": "wav"}}

    one = [{"role": "user", "content": [clip_part("tone"), text_part("What is said in the clip?")]}]

    def prompt_of(messages, **more):
        status, d = post(url, "/tokenize", {"messages": messages, **more})
        assert status == 200, (status, d)
        return d["tokens"]

    def runs(tokens):
        """Each run of the audio token: its length, and whether the marks stand either side of it."""
        out, i = [], 0
        while i < len(tokens):
            if tokens[i] == audio:
                j = i
                while j < len(tokens) and tokens[j] == audio:
                    j += 1
                out.append((j - i, i > 0 and tokens[i - 1] == start and j < len(tokens) and tokens[j] == end))
                i = j
            else:
                i += 1
        return out

    def ask(messages, **more):
        status, d = post(url, "/v1/chat/completions", chat(messages, **more))
        assert status == 200, (status, d)
        return d

    @check
    def the_model_says_it_hears():
        status, d = post(url, "/api/show", {"model": served(url)})
        assert status == 200 and "audio" in d["capabilities"], (status, d)
        with urllib.request.urlopen(url + "/v1/glyd/info", timeout=30) as r:
            info = json.loads(r.read())
        m = info["modalities"]
        assert "audio" in m["input"] and m["audio"]["sample_rate"] == 24000 and m["audio"]["samples_per_token"] == per, m
        assert m["audio"]["formats"] == ["wav"] and m["audio"]["max_seconds"] == 60, m

    @check
    def a_clip_is_its_tokens_between_its_marks():
        tokens = prompt_of(one)
        assert runs(tokens) == [(count["tone"], True)], (runs(tokens), count["tone"])
        d = ask(one)
        assert d["usage"]["prompt_tokens"] == len(tokens), (d["usage"], len(tokens))
        plain = ask([{"role": "user", "content": [text_part("What is said in the clip?")]}])
        assert d["usage"]["prompt_tokens"] - plain["usage"]["prompt_tokens"] == count["tone"] + 2, (d["usage"], plain["usage"])
        assert d["usage"]["completion_tokens"] >= 1 and d["choices"][0]["finish_reason"] in ("length", "stop"), d

    @check
    def clips_at_other_rates_are_resampled():
        for name in ("low", "wide"):
            tokens = prompt_of([{"role": "user", "content": [clip_part(name), text_part("And this one?")]}])
            assert runs(tokens) == [(count[name], True)], (name, runs(tokens), count[name])
        assert ask([{"role": "user", "content": [clip_part("wide"), text_part("And this one?")]}])["usage"]["completion_tokens"] >= 1

    @check
    def the_same_clip_twice_is_the_same_reply_and_another_clip_another():
        def said_of(name, salt, words="What is said in the clip?"):
            d = ask([{"role": "user", "content": [clip_part(name), text_part(words)]}], logprobs=True, ignore_eos=True, cache_salt=salt)
            written = d["choices"][0]["logprobs"]["content"]
            assert len(written) == 8, d
            return [t["token"] for t in written], d["usage"]["prompt_tokens"], [t["logprob"] for t in written]

        said = twice(lambda *of: said_of("tone", *of))
        # (a clip of the same length and another sound: the same count of tokens and another prompt to the model: its rows reach the text)
        other = said_of("hum", "other")
        assert other[1] == said[0][1] and (other[0], other[2]) != (said[0][0], said[0][2]), (other, said[0])

    @check
    def two_clips_and_an_image_in_a_message():
        s = Settings(directory)
        messages = [{"role": "user", "content": [clip_part("tone"), text_part("then"), image_part("wide"), clip_part("low", "audio_url"), text_part("Which is louder?")]}]
        tokens = prompt_of(messages)
        assert runs(tokens) == [(count["tone"], True), (count["low"], True)], runs(tokens)
        assert tokens.count(s.image_token) == s.tokens(*SIZES["wide"]), (tokens.count(s.image_token), s.tokens(*SIZES["wide"]))
        d = ask(messages)
        assert d["usage"]["prompt_tokens"] == len(tokens) and d["usage"]["completion_tokens"] >= 1, d["usage"]

    @check
    def an_audio_url_part_is_the_same_prompt():
        assert prompt_of([{"role": "user", "content": [clip_part("tone", "audio_url"), text_part("What is said in the clip?")]}]) == prompt_of(one)

    @check
    def a_stream_with_a_clip():
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(chat(one, stream=True, stream_options={"include_usage": True})).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            lines = [line.decode().strip() for line in r]
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]
        usage = [e["usage"] for e in events if e.get("usage")]
        assert "data: [DONE]" in lines and usage and usage[-1]["prompt_tokens"] == len(prompt_of(one)), (usage, lines[-3:])

    @check
    def ollamas_images_carry_a_clip():
        # (Ollama sends a clip in a message's `images`, told apart by its bytes; its place follows the message's text, as an image's does)
        same = [{"role": "user", "content": [text_part("What is said in the clip?"), clip_part("tone")]}]
        body = {"model": "tiny", "stream": False, "options": {"num_predict": 8, "temperature": 0}}
        status, d = post(url, "/api/chat", {**body, "messages": [{"role": "user", "content": "What is said in the clip?", "images": [wav_b64("tone")]}]})
        assert status == 200 and d["done"] and d["eval_count"] >= 1, (status, d)
        assert d["prompt_eval_count"] == len(prompt_of(same)), (d["prompt_eval_count"], len(prompt_of(same)))

    @check
    def what_is_not_read_is_refused_in_words():
        def refused(part, said, role="user"):
            status, d = post(url, "/v1/chat/completions", chat([{"role": role, "content": [part]}, {"role": "user", "content": "hi"}]))
            assert status == 400 and said in d["error"]["message"], (status, d, said)

        mp3 = base64.b64encode(b"ID3\x04\x00\x00\x00\x00\x00\x00" + bytes(64)).decode()
        refused({"type": "input_audio", "input_audio": {"data": mp3, "format": "mp3"}}, "a clip of mp3")
        refused({"type": "input_audio", "input_audio": {"data": base64.b64encode(b"not a clip").decode(), "format": "wav"}}, "not a WAV file")
        refused(clip_part("long"), "a clip may be 60 seconds at most")
        refused(clip_part("tone"), "System message cannot contain audio", role="system")
        # (and the server goes on answering)
        assert ask(one)["usage"]["prompt_tokens"] == len(prompt_of(one))


def exact(url, clips):
    """Exact replies (docs/serve-api.md): a request's reply is the same tokens and log-probabilities whatever the server is doing, with images and clips too."""
    import threading
    import time

    turn = [{"role": "user", "content": [image_part("tall"), text_part("What is in the picture?")]}, {"role": "assistant", "content": "A red disc."}]
    asked = {
        "an image": [{"role": "user", "content": [image_part("wide"), text_part("What is in the picture?")]}],
        "another of its size": [{"role": "user", "content": [image_part("other"), text_part("What is in the picture?")]}],
        "two images": [{"role": "user", "content": [image_part("wide"), image_part("tall"), text_part("Which is taller?")]}],
        "an image in a turn before": [*turn, {"role": "user", "content": "And beside it?"}],
        "text alone": [{"role": "user", "content": "Name a colour, then a shape, then a number. " * 6}],
    }
    if clips:
        clip = {"type": "input_audio", "input_audio": {"data": wav_b64("tone"), "format": "wav"}}
        asked["a clip"] = [{"role": "user", "content": [clip, text_part("What is said in the clip?")]}]
        asked["a clip and an image"] = [{"role": "user", "content": [clip, image_part("wide"), text_part("Which is louder?")]}]

    def said(what, salt):
        """The reply's tokens, each with its log-probability and those of the three likeliest there."""
        more = {"max_tokens": 24, "logprobs": True, "top_logprobs": 3, "ignore_eos": True, "cache_salt": f"{what} {salt}"}
        status, d = post(url, "/v1/chat/completions", chat(asked[what], **more))
        assert status == 200, (what, status, d)
        written = d["choices"][0]["logprobs"]["content"]
        assert len(written) == 24, (what, len(written))
        return [(t["token"], t["logprob"], [(o["token"], o["logprob"]) for o in t["top_logprobs"]]) for t in written]

    def together(salt, order, apart=0.0):
        """Every request of `order` at once, or `apart` seconds after the one before it, each from a client of its own."""
        got = {}

        def one(what):
            try:
                got[what] = said(what, salt)
            except Exception as e:  # noqa: BLE001 (compared below: it is not the reply)
                got[what] = repr(e)

        users = [threading.Thread(target=one, args=(what,)) for what in order]
        for user in users:
            user.start()
            time.sleep(apart)
        for user in users:
            user.join()
        return got

    def same(how, got):
        other = [what for what in got if got[what] != alone[what]]
        for what in other:
            n = next((i for i, (a, b) in enumerate(zip(alone[what], got[what])) if a != b), 0)
            print(f"  {what}, {how}: from token {n} on: alone {alone[what][n]}, then {got[what][n] if isinstance(got[what], list) else got[what]}")
        assert not other and len(got) == len(asked), f"{how}: the replies to {other} are not those they get alone"

    with urllib.request.urlopen(url + "/v1/glyd/info", timeout=30) as r:
        info = json.loads(r.read())
    names = list(asked)
    alone = {what: said(what, "alone") for what in names}

    @check
    def the_server_reads_images_and_holds_exact_replies():
        assert info["defaults"]["exact_replies"] is True, info["defaults"]
        status, d = post(url, "/api/show", {"model": served(url)})
        assert status == 200 and "vision" in d["capabilities"], (status, d)

    @check
    def the_pictures_reach_the_text():
        # (two pictures of one size: other replies, so that the replies held below are to what was sent)
        assert alone["an image"] != alone["another of its size"]

    @check
    def each_alone_a_second_time():
        # (read whole again, nothing of it in the cache)
        same("alone again", {what: said(what, "again") for what in names})

    @check
    def all_at_once():
        same("all at once", together("at once", names))

    @check
    def arriving_while_others_are_answered():
        same("arriving apart", together("apart", names[::-1], 0.03))

    @check
    def asked_again_from_the_cache():
        # (where the model's way keeps prompts, each goes on from its own; where nothing is kept, it is read whole)
        same("from the cache, at once", together("alone", names))


def text(url):
    plain = [{"role": "user", "content": "abc abc"}]

    def ask(messages):
        status, d = post(url, "/v1/chat/completions", chat(messages))
        assert status == 200, (status, d)
        return d["usage"]["prompt_tokens"]

    @check
    def the_model_says_it_reads_text_alone():
        status, d = post(url, "/api/show", {"model": served(url)})
        assert status == 200 and "vision" not in d["capabilities"], (status, d)

    @check
    def an_image_url_part_is_refused_in_words():
        for path, body in [
            ("/v1/chat/completions", chat([{"role": "user", "content": [text_part("abc abc"), image_part("wide")]}])),
            ("/tokenize", {"messages": [{"role": "user", "content": [image_part("wide")]}]}),
        ]:
            status, d = post(url, path, body)
            assert status == 400, (path, status, d)
            said = d["error"]["message"]
            assert "image_url" in said and "this model reads text only" in said, (path, said)
            assert d["error"].get("type") == "invalid_request_error", (path, d)

    @check
    def ollamas_images_are_refused_in_words():
        body = {"model": "tiny", "stream": False, "options": {"num_predict": 8}}
        for path, more in [
            ("/api/chat", {"messages": [{"role": "user", "content": "abc abc", "images": [b64("wide")]}]}),
            ("/api/generate", {"prompt": "abc abc", "images": [b64("wide")]}),
        ]:
            status, d = post(url, path, {**body, **more})
            assert status == 400 and "this model reads text only" in str(d.get("error")), (path, status, d)

    @check
    def an_input_audio_part_is_refused_in_words():
        clip = {"type": "input_audio", "input_audio": {"data": wav_b64("low"), "format": "wav"}}
        for path, body in [
            ("/v1/chat/completions", chat([{"role": "user", "content": [text_part("abc abc"), clip]}])),
            ("/tokenize", {"messages": [{"role": "user", "content": [clip]}]}),
        ]:
            status, d = post(url, path, body)
            assert status == 400 and "input_audio" in d["error"]["message"] and "this model reads text only" in d["error"]["message"], (path, status, d)

    @check
    def an_anthropic_image_block_is_refused_in_words():
        # (docs/serve-api.md: a model with no vision tower refuses an Anthropic image block as the other routes refuse an image, in Anthropic's error shape)
        block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64("wide")}}
        content = [block, {"type": "text", "text": "abc abc"}]
        for path, body in [
            ("/v1/messages", {"model": "tiny", "max_tokens": 8, "messages": [{"role": "user", "content": content}]}),
            ("/v1/messages/count_tokens", {"model": "tiny", "messages": [{"role": "user", "content": content}]}),
        ]:
            status, d = post(url, path, body, {"anthropic-version": "2023-06-01"})
            assert status == 400 and d.get("type") == "error", (path, status, d)
            assert d["error"]["type"] == "invalid_request_error" and "this model reads text only" in d["error"]["message"], (path, d)

    @check
    def the_server_goes_on_answering():
        assert ask(plain) >= 7


def main():
    mode, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if mode == "make" and len(args) == 1:
        for name in ("wide", "tall", "large"):
            open(f"{args[0]}/{name}.png", "wb").write(PICTURES[name])
        # (a clip for an audio tower: 1.3 s of a rising tone at 24 kHz, mono, 16-bit, not a whole number of tokens)
        with wave.open(f"{args[0]}/tone.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            n = 31200
            w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * (200 + 600 * i / n) * i / 24000))) for i in range(n)))
        # (and one at 16 kHz, which the reader resamples to the tower's rate)
        open(f"{args[0]}/low.wav", "wb").write(wav("low"))
        return 0
    if mode == "see" and len(args) in (2, 3) and args[2:] in ([], ["deaf"]):
        see(args[0].rstrip("/"), args[1])
        # (a model whose family reads audio too: its clips, or on a device that reads none their refusal)
        if json.load(open(f"{args[1]}/config.json")).get("audio_config"):
            (deaf if args[2:] else hear)(args[0].rstrip("/"), args[1])
    elif mode == "exact" and len(args) in (2, 3) and args[2:] in ([], ["deaf"]):
        reads_clips = bool(json.load(open(f"{args[1]}/config.json")).get("audio_config")) and not args[2:]
        exact(args[0].rstrip("/"), reads_clips)
    elif mode == "text" and len(args) == 1:
        text(args[0].rstrip("/"))
    else:
        print(__doc__)
        return 2
    print(f"{len(failures)} failed" if failures else "all passed")
    return len(failures)


if __name__ == "__main__":
    sys.exit(main())
