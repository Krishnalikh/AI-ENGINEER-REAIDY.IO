```markdown
# Real-Time OCR-based Form Processing Service (field-driven) — GUI addition

This project now includes a simple desktop GUI (Tkinter) to run OCR + validation locally without using the FastAPI service.

New file:
- gui/app_gui.py — Tkinter GUI that loads a scanned image, accepts a list of requested fields, runs the OCRProcessor and Validator modules, and displays results.

Requirements
- The same requirements from requirements.txt (Pillow, numpy, OpenCV, pytesseract, scikit-learn, etc.)
- On some platforms you must also install the OS package for Tkinter:
  - Ubuntu/Debian: `sudo apt-get install -y python3-tk`
  - macOS: Tkinter is usually included with the official Python installer
  - Windows: the standard Python installer includes Tcl/Tk

How to run the GUI
1. From the project root (where the `ocr/` and `validator.py` modules exist), run:
   ```bash
   python gui/app_gui.py
   ```
   or
   ```bash
   python -m gui.app_gui
   ```

2. In the GUI:
   - Click "Browse..." to pick a scanned image (jpg/png/tiff/etc.)
   - Edit the "Fields" box to specify the fields you want extracted. Format:
     - JSON array string: `["Name","Email","Phone"]`
     - or comma-separated: `Name,Email,Phone`
     - If empty, the GUI attempts to extract a set of known fields.
   - Click "Process".
   - Results appear in the table and as pretty JSON below.

Notes
- The GUI uses the same OCRProcessor and Validator logic as the FastAPI service. Use whichever interface you prefer (desktop GUI for manual testing or API for programmatic access).
- For production deployments, keep the FastAPI + Docker setup and use a lightweight web client or the GUI as a local utility.
```