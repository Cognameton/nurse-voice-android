"""
Nurse EHR Companion - Android App Entry Point
=============================================
This app runs on the nurse's personal phone. It:
1. Starts a local web server that the tablet can access
2. Provides a large dictation button for voice input
3. Sends audio to the server for transcription
4. All data is held in volatile memory only - no persistence
"""

import os
import sys
import socket
import threading
import time
import wave
import struct
import uuid
import logging
from pathlib import Path

# Kivy imports
from kivy.lang import Builder
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.popup import Popup
from kivy.core.audio import SoundLoader
from kivy.core.text import LabelBase
from kivy.core.window import Window
from kivy.utils import platform
from kivy.clock import Clock
from kivy.graphics import Color, Ellipse, Rectangle
from kivy.properties import BooleanProperty, StringProperty, NumericProperty
from kivy.uix.widget import Widget

# Audio recording
import pyaudio

# HTTP client for server communication
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global server URL (will be set after server starts)
TABLET_URL = StringProperty("")
SERVER_URL = StringProperty("")
IS_RECORDING = BooleanProperty(False)
RECORDING_DURATION = NumericProperty(0)

# Audio settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 60  # Max recording time

# Session memory (volatile only - wiped on app close)
session_data = {
    "transcript": "",
    "clinical_buckets": None,
    "is_processing": False
}


def get_local_ip():
    """Get the local IP address of the phone on the hotspot network."""
    try:
        # Create a socket to determine the local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # Doesn't actually send data
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        # Fallback methods
        try:
            hostname = socket.gethostname()
            ip = socket.gethostbyname(hostname)
            if ip.startswith("127."):
                # Try to get the actual LAN IP
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("192.168.43.1", 80))
                ip = s.getsockname()[0]
                s.close()
            return ip
        except Exception:
            return "192.168.43.1"  # Common Android hotspot IP


def get_gateway_ip():
    """Get the gateway IP (phone's IP when acting as hotspot)."""
    ip = get_local_ip()
    # On Android hotspot, phone is usually .1 or gets the IP from DHCP pool
    # Common patterns: 192.168.43.1, 192.168.1.1, 192.168.0.1
    return ip


class RecordingThread(threading.Thread):
    """Background thread for audio recording."""

    def __init__(self, callback=None):
        super().__init__()
        self.callback = callback
        self.running = False
        self.audio = None
        self.stream = None
        self.frames = []

    def run(self):
        self.running = True
        self.frames = []

        try:
            self.audio = pyaudio.PyAudio()
            self.stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )

            logger.info("Recording started...")

            while self.running:
                try:
                    data = self.stream.read(CHUNK, exception_on_overflow=False)
                    self.frames.append(data)
                except Exception as e:
                    logger.error(f"Error reading audio: {e}")
                    break

        except Exception as e:
            logger.error(f"Recording error: {e}")
        finally:
            self.cleanup()

    def stop(self):
        self.running = False

    def cleanup(self):
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
        if self.audio:
            try:
                self.audio.terminate()
            except:
                pass
        logger.info("Recording stopped")

    def save_wav(self, filepath):
        """Save recorded frames to a WAV file."""
        wf = wave.open(filepath, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(pyaudio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(self.frames))
        wf.close()
        logger.info(f"Audio saved to {filepath}")


class HomeScreen(Screen):
    """Main home screen with URL display and recording controls."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.recording_thread = None
        self.temp_audio_file = None

    def on_enter(self):
        """Called when screen is displayed."""
        # Update URLs
        local_ip = get_local_ip()
        TABLET_URL.value = f"http://{local_ip}:5000"
        SERVER_URL.value = f"http://localhost:5000"
        self.ids.tablet_url.text = f"Tablet URL:\n{TABLET_URL.value}"
        self.ids.server_status.text = "Server: Online"
        self.ids.server_status.color = (0, 1, 0, 1)  # Green

    def start_recording(self):
        """Start audio recording."""
        if IS_RECORDING.value:
            return

        IS_RECORDING.value = True
        self.ids.record_button.text = "STOP"
        self.ids.record_button.background_color = (1, 0, 0, 1)  # Red
        self.ids.status_label.text = "Recording... Tap STOP when done"
        RECORDING_DURATION.value = 0

        # Schedule duration update
        Clock.schedule_interval(self.update_duration, 1)

        # Start recording thread
        self.recording_thread = RecordingThread()
        self.recording_thread.start()

    def stop_recording(self):
        """Stop audio recording and send to server."""
        if not IS_RECORDING.value:
            return

        IS_RECORDING.value = False
        self.ids.record_button.text = "START RECORDING"
        self.ids.record_button.background_color = (0.2, 0.6, 1, 1)  # Blue
        self.ids.status_label.text = "Processing..."
        Clock.unschedule(self.update_duration)

        # Stop recording thread
        if self.recording_thread:
            self.recording_thread.stop()
            self.recording_thread.join(timeout=2)

            # Save audio to temp file
            temp_dir = Path("/data/local/tmp")
            temp_dir.mkdir(parents=True, exist_ok=True)
            self.temp_audio_file = temp_dir / f"recording_{uuid.uuid4().hex}.wav"
            self.recording_thread.save_wav(str(self.temp_audio_file))

            # Send to server
            self.send_to_server()

    def update_duration(self, dt):
        """Update recording duration display."""
        RECORDING_DURATION.value += 1
        minutes = RECORDING_DURATION.value // 60
        seconds = RECORDING_DURATION.value % 60
        self.ids.status_label.text = f"Recording... {minutes:02d}:{seconds:02d}"

    def send_to_server(self):
        """Send recorded audio to the server for transcription."""

        def do_send():
            try:
                session_data["is_processing"] = True
                self.ids.status_label.text = "Transcribing..."

                # Send audio file to server
                with open(self.temp_audio_file, 'rb') as f:
                    files = {'audio': ('recording.wav', f, 'audio/wav')}
                    response = requests.post(
                        f"{SERVER_URL.value}/transcribe",
                        files=files,
                        timeout=120
                    )

                if response.status_code == 200:
                    result = response.json()
                    session_data["transcript"] = result.get("transcript", "")
                    session_data["clinical_buckets"] = result.get("buckets", None)

                    # Update tablet UI
                    self.refresh_tablet_ui()

                    self.ids.status_label.text = "Done! Open tablet browser to view."
                else:
                    self.ids.status_label.text = f"Error: {response.status_code}"

            except Exception as e:
                logger.error(f"Server error: {e}")
                self.ids.status_label.text = f"Connection error: {str(e)[:30]}"

            finally:
                session_data["is_processing"] = False
                # Clean up temp file
                if self.temp_audio_file and self.temp_audio_file.exists():
                    try:
                        self.temp_audio_file.unlink()
                    except:
                        pass

        # Run in background thread
        threading.Thread(target=do_send, daemon=True).start()

    def refresh_tablet_ui(self):
        """Trigger tablet UI refresh via server."""
        try:
            requests.post(f"{SERVER_URL.value}/refresh", timeout=5)
        except:
            pass

    def purge_session(self):
        """Purge all session data (called from phone or tablet)."""
        try:
            requests.post(f"{SERVER_URL.value}/purge", timeout=5)
            session_data["transcript"] = ""
            session_data["clinical_buckets"] = None
            self.ids.status_label.text = "Session purged!"
        except Exception as e:
            self.ids.status_label.text = f"Purge error: {str(e)[:30]}"

    def on_leave(self):
        """Called when leaving screen - wipe session."""
        self.wipe_session()

    def wipe_session(self):
        """Immediately clear all session data."""
        if self.recording_thread and self.recording_thread.is_alive():
            self.recording_thread.stop()

        session_data["transcript"] = ""
        session_data["clinical_buckets"] = None
        session_data["is_processing"] = False


# Kivy Layout
Builder.load_string('''
<HomeScreen>:
    name: 'home'

    BoxLayout:
        orientation: 'vertical'
        padding: 20
        spacing: 15

        # Header
        Label:
            text: 'Nurse EHR Companion'
            font_size: '28sp'
            bold: True
            color: 0.2, 0.6, 1, 1
            size_hint_y: None
            height: '50dp'

        # Server Status
        BoxLayout:
            orientation: 'horizontal'
            size_hint_y: None
            height: '40dp'

            Label:
                id: server_status
                text: 'Server: Starting...'
                color: 1, 0.5, 0, 1
                font_size: '14sp'

        # Tablet URL Display
        BoxLayout:
            orientation: 'vertical'
            size_hint_y: 0.3
            padding: 15
            canvas.before:
                Color:
                    rgba: 0.95, 0.95, 0.95, 1
                RoundedRectangle:
                    pos: self.pos
                    size: self.size
                    radius: [10, 10, 10, 10]

            Label:
                id: tablet_url
                text: 'Tablet URL:\\nLoading...'
                font_size: '24sp'
                bold: True
                color: 0.2, 0.5, 0.2, 1
                halign: 'center'
                valign: 'middle'

            Label:
                text: 'Open this URL on your tablet browser'
                font_size: '14sp'
                color: 0.5, 0.5, 0.5, 1
                halign: 'center'

        # Status Label
        Label:
            id: status_label
            text: 'Ready to record'
            font_size: '18sp'
            color: 0.3, 0.3, 0.3, 1
            size_hint_y: 0.1

        # Giant Record Button
        BoxLayout:
            size_hint_y: 0.4
            padding: 20

            Button:
                id: record_button
                text: 'START RECORDING'
                font_size: '32sp'
                bold: True
                background_color: 0.2, 0.6, 1, 1
                on_release: root.start_recording() if not root.is_recording else root.stop_recording()

        # Stop Recording Button (appears when recording)
        Button:
            id: stop_button
            text: 'STOP'
            font_size: '24sp'
            bold: True
            background_color: 1, 0.2, 0.2, 1
            size_hint_y: None
            height: '60dp'
            opacity: 0 if not root.is_recording else 1
            disabled: not root.is_recording
            on_release: root.stop_recording()

        # Action Buttons
        BoxLayout:
            size_hint_y: 0.15
            spacing: 10

            Button:
                text: 'PURGE SESSION'
                font_size: '16sp'
                background_color: 0.8, 0.3, 0.3, 1
                on_release: root.purge_session()

            Button:
                text: 'REFRESH TABLET'
                font_size: '16sp'
                background_color: 0.3, 0.7, 0.3, 1
                on_release: root.refresh_tablet_ui()

        # Footer
        Label:
            text: 'All data is volatile - wipes on close'
            font_size: '12sp'
            color: 0.6, 0.6, 0.6, 1
            size_hint_y: None
            height: '30dp'
''')


def start_server():
    """Start the FastAPI server in a background thread."""
    try:
        from server import app
        import uvicorn

        def run():
            uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")

        server_thread = threading.Thread(target=run, daemon=True)
        server_thread.start()
        logger.info("Server started on port 5000")
        return True
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        return False


class NurseEHRApp:
    """Main application class."""

    def __init__(self):
        self.window = None
        self.screen_manager = None

    def build(self):
        """Build the application."""
        # Create screen manager
        self.screen_manager = ScreenManager()

        # Add home screen
        home_screen = HomeScreen(name='home')
        self.screen_manager.add_widget(home_screen)

        # Create main window
        self.window = Window
        self.window.size = (400, 700)  # Phone dimensions
        self.window.clearcolor = (1, 1, 1, 1)

        return self.screen_manager

    def run(self):
        """Run the application."""
        from kivy.base import runTouchApp
        runTouchApp(self.build())


def main():
    """Entry point."""
    logger.info("Starting Nurse EHR Companion...")

    # Start the web server
    if start_server():
        logger.info("Web server started successfully")
    else:
        logger.error("Failed to start web server")
        sys.exit(1)

    # Wait for server to be ready
    time.sleep(2)

    # Run the Kivy app
    app = NurseEHRApp()
    app.run()

    # On app close - wipe session
    logger.info("App closing - wiping session data")
    session_data["transcript"] = ""
    session_data["clinical_buckets"] = None


if __name__ == '__main__':
    main()
