from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from io import BytesIO
from PIL import Image
import numpy as np
import json
from ocr.processor import OCRProcessor
from validator import Validator

app = FastAPI(title="Form OCR Service (field-driven)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

processor = OCRProcessor()   # loads tesseract if configured
validator = Validator()      # small synthetic-trained classifiers

def parse_fields_param(fields_param: str):
    """
    Accepts JSON array string or comma-separated list.
    Returns list of requested field names (trimmed).
    """
    if not fields_param:
        return []
    # Try JSON parse
    try:
        parsed = json.loads(fields_param)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    # fallback comma-separated
    return [f.strip() for f in fields_param.split(",") if f.strip()]

@app.post("/process")
async def process_form(
    file: UploadFile = File(...),
    fields: str = Form("", description="JSON array string of field names OR comma-separated list")
):
    # Validate upload
    if file.content_type.split("/")[0] != "image":
        raise HTTPException(status_code=400, detail="Upload an image file.")
    contents = await file.read()
    try:
        pil = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    img = np.array(pil)[:, :, ::-1]  # PIL RGB -> OpenCV BGR
    requested_fields = parse_fields_param(fields)

    # Run OCR extraction for requested fields (empty list => attempt all known)
    extracted = processor.extract_fields(img, requested_fields)

    # Validate and score fields
    results = {}
    for field, item in extracted.items():
        value = item.get("value", "")
        conf = item.get("confidence", 0.0)
        regex_ok = validator.regex_validate(field, value)
        ml_score = validator.ml_score(field, value, conf)
        # Accept if regex passes OR ML score above 0.5; tune threshold as needed
        accepted = bool(regex_ok or (ml_score >= 0.5))
        results[field] = {
            "value": value,
            "ocr_confidence": float(conf),
            "regex_valid": bool(regex_ok),
            "ml_score": float(ml_score),
            "accepted": bool(accepted),
            "raw": item
        }

    response = {
        "status": "ok",
        "requested_fields": requested_fields,
        "fields": results,
        "meta": {
            "num_fields_requested": len(requested_fields),
            "num_fields_found": len(results)
        }
    }
    return JSONResponse(response)

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8080)