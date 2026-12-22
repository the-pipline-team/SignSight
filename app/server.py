"""HTTP backend for the SignSight web interface."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image, UnidentifiedImageError
from signsight.predict import SignPredictor

HOST = "127.0.0.1"
PORT = 8000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
HTML_PATH = Path(__file__).resolve().parent / "index.html"
_predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = SignPredictor()
    return _predictor

class SignSightHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404, "Not found")
            return
        try:
            body = HTML_PATH.read_bytes()
        except OSError:
            self.send_error(500, "index.html could not be loaded")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            self.send_json(404, {"error": "Endpoint not found."})
            return
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "Upload an image smaller than 10 MB."})
            return
        try:
            image_data = self.rfile.read(content_length)
            with Image.open(BytesIO(image_data)) as uploaded_image:
                image = uploaded_image.convert("RGB")
            result = get_predictor().predict(image)
            self.send_json(200, {"class_index": result["class_index"],
                                "class_name": result["class_name"],
                                "confidence": result["confidence"]})
        except (UnidentifiedImageError, OSError, ValueError):
            self.send_json(400, {"error": "The uploaded file is not a valid image."})
        except (FileNotFoundError, RuntimeError) as error:
            self.send_json(503, {"error": f"Could not load the trained model: {error}"})
        except Exception:
            self.send_json(500, {"error": "Prediction failed. Check the server terminal for details."})

    def log_message(self, format, *args):
        print(f"[SignSight] {self.address_string()} - {format % args}")

def main():
    server = ThreadingHTTPServer((HOST, PORT), SignSightHandler)
    print(f"SignSight is running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SignSight...")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
