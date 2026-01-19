import io
import base64
import numpy as np
from PIL import ImageDraw, ImageFont

from . import utils
from . import models

def predict_word(crop, ort_session, dictionary=None):
    if crop.width < 5 or crop.height < 5:
        return "", 0.0

    tensor = utils.preprocess_crop(crop)
    logits = ort_session.run(None, {ort_session.get_inputs()[0].name: tensor})[0][:, 0, :]
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)

    text, conf = utils.ctc_greedy_decode_with_confidence(probs)

    if conf < 0.85:
        bt, bc = utils.ctc_beam_search_decode(probs)
        if bt:
            text, conf = bt, max(conf, bc)


        # Correct using dynamic dictionary if available
    if dictionary and conf < 0.85:
        text = utils.correct_word_dynamic(text, dictionary)

    # Update dictionary with high-confidence words
    if dictionary and conf >= 0.9 and text:
        dictionary.add(text.lower())


    return (text if conf >= 0.6 else ""), conf

def run_ocr(image, ort_session):
    craft = models.models["craft"]
    boxes = craft.predict(image)[0]["boxes"]

    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    font = ImageFont.load_default()

    words = []
    for box in boxes:
        x, y, w, h = map(int, box)
        crop = utils.safe_crop(image, x, y, x + w, y + h)
        text, conf = predict_word(crop, ort_session, models.dynamic_dictionary)

        bbox = [x, y, x + w, y + h]
        words.append({"text": text, "confidence": conf, "bbox": bbox})

        color = "green" if conf > 0.9 else "orange" if conf > 0.75 else "red"
        draw.rectangle(bbox, outline=color, width=2)
        if text:
            draw.text((x, max(0, y - 12)), f"{text} {conf:.2f}", fill=color, font=font)

    lines = utils.order_words_reading_order(words)

    paragraph_lines = []
    for line in lines:
        texts = [w["text"] for w in line if w["text"]]
        if not texts:
            continue
        paragraph_lines.append({
            "text": " ".join(texts),
            "confidence": float(np.mean([w["confidence"] for w in line]))
        })

    paragraph = "\n".join(l["text"] for l in paragraph_lines)

    # -------- Encode annotated image --------
    buf = io.BytesIO()
    draw_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "paragraph": paragraph,
        "lines": paragraph_lines,
        "words": words,
        "image": f"data:image/png;base64,{img_b64}"
    }
