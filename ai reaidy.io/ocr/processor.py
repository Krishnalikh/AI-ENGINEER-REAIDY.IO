import cv2
import numpy as np
import pytesseract
from pytesseract import Output
import re

# Known label synonyms to improve matching
FIELD_LABEL_SYNONYMS = {
    "Name": ["name", "full name"],
    "Date of Birth": ["date of birth", "dob", "birth date"],
    "Email": ["email", "e-mail"],
    "Phone": ["phone", "telephone", "mobile", "contact"],
    "Address": ["address", "addr"],
    "City": ["city", "town"],
    "Postal": ["zip", "postal", "zipcode", "postal code"]
}

class OCRProcessor:
    def __init__(self, tesseract_cmd: str = None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # Upscale small images for better OCR
        if max(h, w) < 1000:
            scale = 1400.0 / max(h, w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        blur = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 15, 8)
        return th

    def ocr_data(self, img: np.ndarray):
        config = r'--oem 3 --psm 6 -c tessedit_create_hocr=0'
        data = pytesseract.image_to_data(img, output_type=Output.DICT, config=config, lang='eng')
        return data

    def extract_fields(self, bgr_img: np.ndarray, requested_fields: list = None):
        """
        Extract requested fields from image.
        - requested_fields: list of strings the user wants. If empty, attempt to find all known fields.
        Returns dict: {field_name: {"value": str, "confidence": float, "line_text": str}}
        """
        if requested_fields is None:
            requested_fields = []
        th = self.preprocess(bgr_img)
        data = self.ocr_data(th)

        n = len(data['level'])
        # build lines
        lines = {}
        for i in range(n):
            line_key = (data['page_num'][i], data['block_num'][i], data['par_num'][i], data['line_num'][i])
            if line_key not in lines:
                lines[line_key] = {"words": [], "lefts": [], "tops": [], "confs": []}
            word = data['text'][i].strip()
            if word:
                lines[line_key]["words"].append(word)
                lines[line_key]["lefts"].append(data['left'][i])
                lines[line_key]["tops"].append(data['top'][i])
                try:
                    conf_val = int(data['conf'][i])
                except Exception:
                    try:
                        conf_val = float(data['conf'][i])
                    except Exception:
                        conf_val = 0
                lines[line_key]["confs"].append(max(0, conf_val))

        flat_lines = []
        for k, v in lines.items():
            flat_lines.append({
                "text": " ".join(v["words"]),
                "words": v["words"],
                "left": min(v["lefts"]) if v["lefts"] else 0,
                "top": min(v["tops"]) if v["tops"] else 0,
                "conf": float(np.mean(v["confs"])) if v["confs"] else 0.0
            })
        # if user asked nothing, consider all known fields
        all_known = list(FIELD_LABEL_SYNONYMS.keys())
        targets = requested_fields if requested_fields else all_known

        extracted = {}
        used_lines = set()

        # Strict label matching: look for lines containing label tokens
        for idx, ln in enumerate(flat_lines):
            text_low = ln["text"].lower()
            for field in targets:
                # skip if already found
                if field in extracted:
                    continue
                synonyms = FIELD_LABEL_SYNONYMS.get(field, [field])
                for syn in synonyms:
                    if syn in text_low:
                        # value heuristics: after ":" or label token in same line
                        value = self._value_after_label(ln["text"], syn)
                        if not value:
                            # try next line
                            if idx + 1 < len(flat_lines):
                                value = flat_lines[idx + 1]["text"]
                                used_lines.add(idx + 1)
                        extracted[field] = {
                            "value": value.strip() if value else "",
                            "confidence": ln["conf"],
                            "line_text": ln["text"]
                        }
                        used_lines.add(idx)
                        break

        # Fallback: if requested fields like Email, Phone, Date of Birth use regex over full text
        joined_text = "\n".join([ln["text"] for ln in flat_lines])
        if ("Email" in targets) and ("Email" not in extracted):
            m = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', joined_text)
            if m:
                extracted["Email"] = {"value": m.group(0), "confidence": 90.0, "line_text": m.group(0)}
        if ("Phone" in targets) and ("Phone" not in extracted):
            m = re.search(r'(\+?\d{1,3}[\s-]?)?(\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{3,4}', joined_text)
            if m:
                extracted["Phone"] = {"value": m.group(0), "confidence": 85.0, "line_text": m.group(0)}
        if ("Date of Birth" in targets) and ("Date of Birth" not in extracted):
            m = re.search(r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b', joined_text)
            if m:
                extracted["Date of Birth"] = {"value": m.group(0), "confidence": 80.0, "line_text": m.group(0)}

        # If a target still not found, try heuristics: pick likely lines (top-most lines for name, etc.)
        for field in targets:
            if field in extracted:
                continue
            if field == "Name":
                # top-most non-empty line not used
                candidates = [ln for i, ln in enumerate(flat_lines) if i not in used_lines and len(ln["text"].split()) >= 2]
                if candidates:
                    top = sorted(candidates, key=lambda x: x["top"])[0]
                    extracted["Name"] = {"value": top["text"], "confidence": top["conf"], "line_text": top["text"]}
                    continue
            # Generic fallback: try any line containing tokens that match parts of requested field text (loose)
            for ln in flat_lines:
                if ln["text"].strip() and len(ln["text"].split()) <= 8:
                    extracted[field] = {"value": ln["text"], "confidence": ln["conf"], "line_text": ln["text"]}
                    break
            # if still missing, set empty
            if field not in extracted:
                extracted[field] = {"value": "", "confidence": 0.0, "line_text": ""}

        return extracted

    def _value_after_label(self, line_text: str, label: str):
        lower = line_text.lower()
        pos = lower.find(label.lower())
        if pos >= 0:
            after = line_text[pos + len(label):].lstrip(" :\t-")
            if after:
                return after
        if ":" in line_text:
            parts = line_text.split(":", 1)
            if len(parts) > 1:
                return parts[1]
        return ""