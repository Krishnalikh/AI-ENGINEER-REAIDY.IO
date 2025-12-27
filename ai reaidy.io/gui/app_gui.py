import json
import threading
import sys
import os
from io import BytesIO
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
from PIL import Image, ImageTk
import numpy as np

# Ensure project root is on sys.path so imports work when running this script
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ocr.processor import OCRProcessor
from validator import Validator

class OCRGuiApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Form OCR - Simple GUI")
        self.geometry("1000x700")
        self.resizable(True, True)

        # OCR components
        self.processor = OCRProcessor()
        self.validator = Validator()

        self._build_ui()
        self.image_path = None
        self.thumbnail = None

    def _build_ui(self):
        # Top frame for controls
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)

        ttk.Label(top, text="Image:").grid(row=0, column=0, sticky=tk.W)
        self.img_entry = ttk.Entry(top, width=60)
        self.img_entry.grid(row=0, column=1, padx=4, sticky=tk.W)
        ttk.Button(top, text="Browse...", command=self.browse_image).grid(row=0, column=2, padx=4)

        ttk.Label(top, text="Fields (JSON array or CSV):").grid(row=1, column=0, sticky=tk.W, pady=(8,0))
        self.fields_entry = ttk.Entry(top, width=60)
        self.fields_entry.grid(row=1, column=1, padx=4, sticky=tk.W, pady=(8,0))
        self.fields_entry.insert(0, '["Name","Email","Phone"]')

        self.process_btn = ttk.Button(top, text="Process", command=self.on_process)
        self.process_btn.grid(row=1, column=2, padx=4, pady=(8,0))

        self.status_lbl = ttk.Label(top, text="Ready")
        self.status_lbl.grid(row=2, column=0, columnspan=3, sticky=tk.W, pady=(8,0))

        # Middle frame: image preview + results table
        middle = ttk.Frame(self)
        middle.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left: image preview
        img_frame = ttk.LabelFrame(middle, text="Image Preview", width=320, height=240)
        img_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0,8))
        img_frame.pack_propagate(False)
        self.canvas = tk.Canvas(img_frame, width=320, height=240, bg="#eee")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Right: results table
        right_frame = ttk.Frame(middle)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        table_frame = ttk.LabelFrame(right_frame, text="Extracted Fields")
        table_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        cols = ("field", "value", "confidence", "regex", "ml_score", "accepted")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=c.title())
            self.tree.column(c, anchor=tk.W, width=140 if c == "value" else 100, stretch=True)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scrollbar.set)

        # Bottom: JSON output
        out_frame = ttk.LabelFrame(self, text="JSON Output")
        out_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=8, pady=(0,8))
        self.json_text = ScrolledText(out_frame, height=12)
        self.json_text.pack(fill=tk.BOTH, expand=True)

    def browse_image(self):
        path = filedialog.askopenfilename(
            title="Select scanned image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        self.image_path = path
        self.img_entry.delete(0, tk.END)
        self.img_entry.insert(0, path)
        self._load_preview(path)

    def _load_preview(self, path):
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((320, 240), Image.ANTIALIAS)
            self.thumbnail = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(160, 120, image=self.thumbnail)
        except Exception as e:
            messagebox.showerror("Error", f"Could not open image: {e}")

    def on_process(self):
        # read fields param and image path
        path = self.img_entry.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Missing image", "Please select a valid image file first.")
            return
        fields_param = self.fields_entry.get().strip()
        # disable button while running
        self.process_btn.config(state=tk.DISABLED)
        self.status_lbl.config(text="Processing...")
        # run in background thread
        thread = threading.Thread(target=self._worker_process, args=(path, fields_param), daemon=True)
        thread.start()

    def _worker_process(self, path, fields_param):
        try:
            # Load image and convert to BGR numpy array for processor
            pil = Image.open(path).convert("RGB")
            img = np.array(pil)[:, :, ::-1]  # RGB -> BGR
            # parse fields param (accept JSON array or comma separated)
            requested = self._parse_fields_param(fields_param)
            extracted = self.processor.extract_fields(img, requested)
            # validate each
            results = {}
            for field, item in extracted.items():
                value = item.get("value", "")
                conf = item.get("confidence", 0.0)
                regex_ok = self.validator.regex_validate(field, value)
                ml_score = self.validator.ml_score(field, value, conf)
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
                "requested_fields": requested,
                "fields": results,
                "meta": {
                    "num_fields_requested": len(requested),
                    "num_fields_found": len(results)
                }
            }
            # schedule UI update on main thread
            self.after(10, lambda: self._update_ui_with_result(response))
        except Exception as e:
            self.after(10, lambda: messagebox.showerror("Processing error", str(e)))
            self.after(10, lambda: self._reset_ui_state())
        else:
            pass

    def _update_ui_with_result(self, response):
        # update status, enable button
        self.status_lbl.config(text="Done")
        self.process_btn.config(state=tk.NORMAL)
        # populate tree
        for i in self.tree.get_children():
            self.tree.delete(i)
        fields = response.get("fields", {})
        for field, info in fields.items():
            val = info.get("value", "")
            conf = info.get("ocr_confidence", 0.0)
            regex = info.get("regex_valid", False)
            ml = info.get("ml_score", 0.0)
            accepted = info.get("accepted", False)
            self.tree.insert("", tk.END, values=(field, val, f"{conf:.1f}", str(regex), f"{ml:.2f}", str(accepted)))
        # pretty print JSON
        pretty = json.dumps(response, indent=2, ensure_ascii=False)
        self.json_text.delete("1.0", tk.END)
        self.json_text.insert(tk.END, pretty)
        # if thumbnail not loaded (user typed path), load it
        if not self.thumbnail and os.path.exists(self.img_entry.get().strip()):
            self._load_preview(self.img_entry.get().strip())

    def _reset_ui_state(self):
        self.process_btn.config(state=tk.NORMAL)
        self.status_lbl.config(text="Ready")

    def _parse_fields_param(self, fields_param: str):
        if not fields_param:
            return []
        try:
            parsed = json.loads(fields_param)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        # fallback CSV
        return [f.strip() for f in fields_param.split(",") if f.strip()]

if __name__ == "__main__":
    app = OCRGuiApp()
    app.mainloop()