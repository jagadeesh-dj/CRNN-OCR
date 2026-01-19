import numpy as np
from PIL import Image
from rapidfuzz import process
from .config import alphabet, blank_idx, TARGET_HEIGHT


# -------------------- CTC Decoding --------------------
def ctc_greedy_decode_with_confidence(probs):
    pred = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    chars, scores = [], []
    prev = None
    for p, c in zip(pred, confs):
        if p != blank_idx and p != prev:
            chars.append(alphabet[p - 1])
            scores.append(float(c))
        prev = p

    return "".join(chars), float(np.mean(scores)) if scores else 0.0


def ctc_beam_search_decode(probs, beam_width=10):
    T, C = probs.shape
    beams = [("", 1.0)]

    for t in range(T):
        new_beams = {}
        for prefix, score in beams:
            for c in range(C):
                p = probs[t, c]
                if p < 1e-4:
                    continue
                new_prefix = prefix if c == blank_idx else prefix + alphabet[c - 1]
                new_beams[new_prefix] = max(
                    new_beams.get(new_prefix, 0.0),
                    score * float(p),
                )
        beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]

    return beams[0][0], float(beams[0][1])


# -------------------- Utils --------------------
def safe_crop(img, x1, y1, x2, y2):
    x1 = max(0, min(x1, img.width - 1))
    y1 = max(0, min(y1, img.height - 1))
    x2 = max(x1 + 1, min(x2, img.width))
    y2 = max(y1 + 1, min(y2, img.height))
    return img.crop((x1, y1, x2, y2))


def preprocess_crop(crop):
    crop = crop.convert("L")
    w, h = crop.size
    new_w = max(int(w * TARGET_HEIGHT / h), 32)
    crop = crop.resize((new_w, TARGET_HEIGHT), Image.BILINEAR)
    img = np.array(crop, dtype=np.float32) / 255.0
    img = (img - 0.5) / 0.5
    return img[np.newaxis, np.newaxis, :, :]


def correct_word_dynamic(word, dictionary, threshold=80):
    if not dictionary:
        return word
    match, score = process.extractOne(word.lower(), dictionary)
    if score >= threshold:
        return match
    return word


# -------------------- Reading Order --------------------
def order_words_reading_order(words):
    if not words:
        return []

    words = sorted(words, key=lambda w: w["bbox"][1])
    lines = [[words[0]]]

    for w in words[1:]:
        prev = lines[-1][-1]

        y1, y2 = w["bbox"][1], w["bbox"][3]
        py1, py2 = prev["bbox"][1], prev["bbox"][3]

        overlap = min(y2, py2) - max(y1, py1)
        min_h = min(y2 - y1, py2 - py1)

        if overlap / max(min_h, 1) > 0.4:
            lines[-1].append(w)
        else:
            lines.append([w])

    for line in lines:
        line.sort(key=lambda w: w["bbox"][0])

    return lines
