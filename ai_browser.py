import base64
import json
import os
import time
import uuid
import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import requests
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QThreadPool, QRunnable, Signal, QObject, QEvent
from PySide6.QtGui import QImage, QPainter, QPen, QFont, QFontMetrics, QColor, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QTextEdit, QMessageBox
)


APP_DIR = Path.home() / ".aiapp_browser"
APP_DIR.mkdir(parents=True, exist_ok=True)
KEY_PATH = APP_DIR / "device_ed25519.pem"
SESSIONS_PATH = APP_DIR / "sessions.json"


def _ensure_https(url: str) -> str:
    url = url.strip()
    if not url:
        return url
    if "://" not in url:
        url = "https://" + url
    p = urlparse(url)
    # Normalize: keep scheme+netloc, drop path/query/fragment for "domain"
    return urlunparse((p.scheme, p.netloc, "", "", "", ""))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


class SessionStoreMemory:
    def __init__(self):
        self._tokens = {}

    def get_token(self, domain: str) -> str | None:
        return self._tokens.get(domain)

    def set_token(self, domain: str, token: str):
        self._tokens[domain] = token


class DeviceKeysEphemeral:
    def __init__(self):
        self._priv = Ed25519PrivateKey.generate()

    @property
    def public_key_b64(self) -> str:
        pub = self._priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw
        )
        return _b64(pub)

    def sign(self, message: bytes) -> str:
        sig = self._priv.sign(message)
        return _b64(sig)


class ApiClient:
    def __init__(self, keys: DeviceKeysEphemeral, sessions: SessionStoreMemory):
        self.keys = keys
        self.sessions = sessions
        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "AIBrowser/0.1"})

    def _signed_headers(self, method: str, path: str, body_bytes: bytes, domain: str) -> dict:
        ts = str(int(time.time()))
        rid = str(uuid.uuid4())
        body_hash = hashlib.sha256(body_bytes).hexdigest()

        canonical = f"{method.upper()}\n{path}\n{ts}\n{rid}\n{body_hash}".encode("utf-8")
        sig_b64 = self.keys.sign(canonical)

        hdrs = {
            "X-Client-PublicKey": self.keys.public_key_b64,
            "X-Request-Timestamp": ts,
            "X-Request-Id": rid,
            "X-Request-Signature": sig_b64,
        }
        token = self.sessions.get_token(domain)
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        return hdrs

    def register_if_needed(self, domain: str):
        if self.sessions.get_token(domain):
            return
        url = domain + "/api/register"
        body = {
            "public_key": self.keys.public_key_b64,
            "device_name": "MyAIBrowser",
            "client_version": "0.1",
        }
        body_bytes = json.dumps(body).encode("utf-8")
        headers = self._signed_headers("POST", "/api/register", body_bytes, domain)
        r = self.http.post(url, json=body, headers=headers, timeout=120)
        r.raise_for_status()
        token = r.json().get("token")
        if not token:
            raise RuntimeError("Register response missing 'token'")
        self.sessions.set_token(domain, token)

    def home(self, domain: str) -> dict:
        self.register_if_needed(domain)
        url = domain + "/api/home"
        headers = self._signed_headers("GET", "/api/home", b"", domain)
        r = self.http.get(url, headers=headers, timeout=120)
        r.raise_for_status()
        return r.json()

    def submit(self, domain: str, payload: dict) -> dict:
        self.register_if_needed(domain)
        url = domain + "/api/submit"
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self._signed_headers("POST", "/api/submit", body_bytes, domain)
        r = self.http.post(url, json=payload, headers=headers, timeout=120)
        r.raise_for_status()
        return r.json()

@dataclass
class Ping:
    pos: QPointF
    color: QColor


@dataclass
class TextItem:
    anchor: QPointF
    text: str
    color: QColor


class ImageCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

        self.base_image: QImage | None = None
        self.pings: list[Ping] = []
        self.text_items: list[TextItem] = []

        self._mouse_img_pos: QPointF | None = None
        self._active_text_index: int | None = None

        self._font = QFont("Arial", 18)

    def set_image_from_png_bytes(self, png: bytes):
        img = QImage.fromData(png, "PNG")
        if img.isNull():
            raise ValueError("Invalid PNG data")
        self.base_image = img
        self.pings.clear()
        self.text_items.clear()
        self._active_text_index = None
        self.update()

    def _image_rect_in_widget(self) -> QRectF:
        """Aspect-fit target rect for base_image inside widget."""
        if not self.base_image:
            return QRectF(0, 0, 1, 1)
        w = self.width()
        h = self.height()
        iw = self.base_image.width()
        ih = self.base_image.height()
        if iw <= 0 or ih <= 0:
            return QRectF(0, 0, w, h)
        scale = min(w / iw, h / ih)
        tw = iw * scale
        th = ih * scale
        x = (w - tw) / 2
        y = (h - th) / 2
        return QRectF(x, y, tw, th)

    def _widget_to_image(self, p: QPointF) -> QPointF | None:
        if not self.base_image:
            return None
        r = self._image_rect_in_widget()
        if not r.contains(p):
            return None
        iw = self.base_image.width()
        ih = self.base_image.height()
        x = (p.x() - r.x()) * (iw / r.width())
        y = (p.y() - r.y()) * (ih / r.height())
        return QPointF(x, y)

    def _image_to_widget(self, p: QPointF) -> QPointF:
        r = self._image_rect_in_widget()
        iw = self.base_image.width()
        ih = self.base_image.height()
        x = r.x() + p.x() * (r.width() / iw)
        y = r.y() + p.y() * (r.height() / ih)
        return QPointF(x, y)

    def _pixel_luma(self, img_pos: QPointF) -> float:
        if not self.base_image:
            return 255.0
        x = int(max(0, min(self.base_image.width() - 1, img_pos.x())))
        y = int(max(0, min(self.base_image.height() - 1, img_pos.y())))
        c = QColor(self.base_image.pixel(x, y))
        # relative luminance-ish
        return 0.2126 * c.red() + 0.7152 * c.green() + 0.0722 * c.blue()

    def _contrast_text_color(self, img_pos: QPointF) -> QColor:
        # default black; switch to white if background is dark
        return QColor(255, 255, 255) if self._pixel_luma(img_pos) < 128 else QColor(0, 0, 0)

    def _contrast_ping_color(self, img_pos: QPointF) -> QColor:
        # default red; if background is "too red-ish", switch to cyan; if very dark, use white.
        if not self.base_image:
            return QColor(255, 0, 0)
        x = int(max(0, min(self.base_image.width() - 1, img_pos.x())))
        y = int(max(0, min(self.base_image.height() - 1, img_pos.y())))
        bg = QColor(self.base_image.pixel(x, y))
        red = QColor(255, 0, 0)
        dist = abs(bg.red() - red.red()) + abs(bg.green() - red.green()) + abs(bg.blue() - red.blue())
        if self._pixel_luma(img_pos) < 80:
            return QColor(255, 255, 255)
        return QColor(0, 255, 255) if dist < 140 else red

    def mouseMoveEvent(self, event):
        self._mouse_img_pos = self._widget_to_image(event.position())
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.base_image:
            img_pos = self._widget_to_image(event.position())
            if img_pos is not None:
                self.pings.append(Ping(pos=img_pos, color=self._contrast_ping_color(img_pos)))
                # stop active typing when clicking elsewhere
                self._active_text_index = None
                self.update()
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if not self.base_image:
            return

        # Start typing at current mouse position
        if self._mouse_img_pos is None:
            return

        key = event.key()
        text = event.text()

        if key == Qt.Key_Escape:
            self._active_text_index = None
            self.update()
            return

        if key == Qt.Key_Backspace:
            if self._active_text_index is not None:
                item = self.text_items[self._active_text_index]
                item.text = item.text[:-1]
                self.update()
            return

        if not text:
            return

        if self._active_text_index is None:
            color = self._contrast_text_color(self._mouse_img_pos)
            self.text_items.append(TextItem(anchor=self._mouse_img_pos, text="", color=color))
            self._active_text_index = len(self.text_items) - 1

        self.text_items[self._active_text_index].text += text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)

        if not self.base_image:
            p.setPen(Qt.white)
            p.drawText(self.rect(), Qt.AlignCenter, "Enter a domain and click Go")
            return

        target = self._image_rect_in_widget()
        p.drawImage(target, self.base_image)

        # Draw pings + text in widget coordinates
        p.setRenderHint(QPainter.Antialiasing, True)

        # pings
        for ping in self.pings:
            wp = self._image_to_widget(ping.pos)
            pen = QPen(ping.color, 3)
            p.setPen(pen)
            # "ping": circle + crosshair
            radius = 10
            p.drawEllipse(wp, radius, radius)
            p.drawLine(wp.x() - radius - 4, wp.y(), wp.x() + radius + 4, wp.y())
            p.drawLine(wp.x(), wp.y() - radius - 4, wp.x(), wp.y() + radius + 4)

        # text items
        p.setFont(self._font)
        fm = QFontMetrics(self._font)
        for item in self.text_items:
            wp = self._image_to_widget(item.anchor)
            p.setPen(QPen(item.color, 2))
            # baseline adjustment
            p.drawText(wp.x(), wp.y() + fm.ascent(), item.text)

    def annotated_png_bytes(self) -> bytes:
        """Render overlays onto a copy of base image and return PNG bytes."""
        if not self.base_image:
            return b""

        img = self.base_image.copy()
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setFont(self._font)
        fm = QFontMetrics(self._font)

        for ping in self.pings:
            pen = QPen(ping.color, 6)
            painter.setPen(pen)
            radius = 18
            painter.drawEllipse(ping.pos, radius, radius)
            painter.drawLine(ping.pos.x() - radius - 8, ping.pos.y(),
                            ping.pos.x() + radius + 8, ping.pos.y())
            painter.drawLine(ping.pos.x(), ping.pos.y() - radius - 8,
                            ping.pos.x(), ping.pos.y() + radius + 8)

        for item in self.text_items:
            painter.setPen(QPen(item.color, 4))
            painter.drawText(item.anchor.x(),
                            item.anchor.y() + fm.ascent(),
                            item.text)

        painter.end()
        from PySide6.QtCore import QBuffer, QByteArray
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QBuffer.WriteOnly)
        img.save(buf, "PNG")   # ← PNG (no quality param)
        return bytes(ba)

    def original_png_bytes(self) -> bytes:
        if not self.base_image:
            return b""

        from PySide6.QtCore import QBuffer, QByteArray
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QBuffer.WriteOnly)
        self.base_image.save(buf, "PNG")
        return bytes(ba)

class WorkerSignals(QObject):
    ok = Signal(object)
    err = Signal(str)


class NetworkTask(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = WorkerSignals()

    def run(self):
        try:
            res = self.fn()
            self.signals.ok.emit(res)
        except Exception as e:
            self.signals.err.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI App Browser (PNG + Text)")
        self.resize(1000, 720)

        self.sessions = SessionStoreMemory()
        self.keys = DeviceKeysEphemeral()
        self.api = ApiClient(self.keys, self.sessions)
        self.pool = QThreadPool.globalInstance()

        self.domain = ""

        # UI
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)

        top = QHBoxLayout()
        self.domain_input = QLineEdit()
        self.domain_input.setText("http://localhost:8000")
        self.domain_input.setPlaceholderText("example.com or https://example.com")
        self.go_btn = QPushButton("Go")
        top.addWidget(self.domain_input, 1)
        top.addWidget(self.go_btn)
        layout.addLayout(top)

        self.canvas = ImageCanvas()
        layout.addWidget(self.canvas, 1)

        self.text_input = QTextEdit()
        sc1 = QShortcut(QKeySequence("Ctrl+Return"), self.text_input)
        sc1.activated.connect(self.on_submit)
        sc2 = QShortcut(QKeySequence("Ctrl+Enter"), self.text_input)
        sc2.activated.connect(self.on_submit)
        self.text_input.setPlaceholderText("Free text (Ctrl+Enter to send)")
        self.text_input.setFixedHeight(120)
        layout.addWidget(self.text_input)

        self.go_btn.clicked.connect(self.on_go)
        self.domain_input.returnPressed.connect(self.on_go)

        self.last_payload_text = ""

    def _show_error(self, msg: str):
        QMessageBox.critical(self, "Error", msg)

    def on_go(self):
        domain = _ensure_https(self.domain_input.text())
        if not domain:
            return
        self.domain = domain
        self.fetch_home()

    def fetch_home(self):
        domain = self.domain
        if not domain:
            return

        def job():
            return self.api.home(domain)

        task = NetworkTask(job)
        task.signals.ok.connect(self._on_home_ok)
        task.signals.err.connect(self._show_error)
        self.pool.start(task)

    def _on_home_ok(self, data: dict):
        try:
            png = _unb64(data["image"])
            self.canvas.set_image_from_png_bytes(png)
            self.last_payload_text = data.get("payload", "")
        except Exception as e:
            self._show_error(f"Bad home payload: {e}")

    def on_submit(self):
        domain = self.domain
        if not domain or not self.canvas.base_image:
            return

        original = self.canvas.original_png_bytes()
        annotated = self.canvas.annotated_png_bytes()
        text = self.text_input.toPlainText()

        payload = {
            "image_original": _b64(original),
            "image_annotated": _b64(annotated),
            "text": text,
            "payload": self.last_payload_text,
        }

        def job():
            return self.api.submit(domain, payload)

        task = NetworkTask(job)
        task.signals.ok.connect(self._on_submit_ok)
        task.signals.err.connect(self._show_error)
        self.pool.start(task)

    def _on_submit_ok(self, data: dict):
        # show next frame
        self._on_home_ok(data)
        # optional: clear free text
        # self.text_input.clear()


def main():
    app = QApplication([])
    w = MainWindow()
    w.show()
    app.exec()


if __name__ == "__main__":
    main()

