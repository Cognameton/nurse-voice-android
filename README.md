# Nurse EHR Companion

A zero-retention voice documentation app for home health nurses. The nurse's personal phone acts as a local server, allowing their work tablet to access structured clinical notes over Wi-Fi hotspot.

## Architecture

```
┌─────────────────┐         Wi-Fi Hotspot         ┌─────────────────┐
│   Nurse's Phone │◄────────────────────────────►│   Work Tablet   │
│                 │                                │                 │
│  ┌───────────┐  │       ┌──────────────┐        │  ┌───────────┐  │
│  │ Kivy App │  │       │ FastAPI      │        │  │ Browser   │  │
│  │          │──┼──────►│ Server       │◄───────┼──│ UI        │  │
│  │  🎤 Dictate │  │       │ /transcribe │        │  │           │  │
│  └───────────┘  │       │ /session     │        │  │ 5 Buckets │  │
│        │        │       │ /purge       │        │  │ Copy btns │  │
│        ▼        │       └──────────────┘        │  └───────────┘  │
│  ┌───────────┐  │                                │                 │
│  │ Whisper   │  │       ╔═══════════════╗       │                 │
│  │ (Medical   │  │       ║  VOLATILE     ║       │                 │
│  │  Prompt)   │  │       ║  MEMORY ONLY  ║       │                 │
│  └───────────┘  │       ║  (Zero-Retention)║     │                 │
│                 │       ╚═══════════════╝       │                 │
└─────────────────┘                                └─────────────────┘
```

## Features

### Voice Dictation
- One-tap recording on phone
- Medical vocabulary-enhanced transcription
- faster-whisper with `base.en` model (int8 quantized)

### Clinical Documentation
- Automatic organization into 5 buckets:
  - **Subjective** - Patient-reported symptoms
  - **Objective** - Observable findings
  - **Interventions** - Nursing interventions
  - **Teach-Back** - Education provided
  - **Care Coordination** - Referrals, follow-ups

### Zero-Retention Security
- All data held in volatile RAM only
- Instant purge on button press or app close
- No database, no logs, no persistence
- HIPAA-compliant by design

### Multi-Device Access
- Phone shows tablet URL: `http://192.168.x.x:5000`
- Tablet browser accesses full UI
- Copy buttons for each clinical section
- Works over Wi-Fi hotspot (no internet needed)

## Medical Vocabulary

The Whisper prompt includes:
- OASIS-E2 terminology
- HCHB acronyms (BID, PRN, SN, etc.)
- Common medications (metoprolol, atorvastatin, lisinopril, gabapentin)
- Wound care terms (granulation, slough, exudate, staging)
- Home health documentation phrases

## Installation

### Prerequisites

```bash
# Install Python 3.10+
python --version

# Install Buildozer (for Android APK)
pip install buildozer

# Install dependencies (for local testing)
pip install -r requirements.txt
```

### Local Testing (Desktop)

```bash
# Start the server
python server.py

# In another terminal, test with curl
curl -X POST http://localhost:5000/transcribe \
  -F "audio=@test_audio.wav"

# Open browser to see tablet UI
open http://localhost:5000
```

### Build Android APK

```bash
# Initialize buildozer (first time only)
buildozer init

# Build debug APK
buildozer debug

# Build release APK
buildozer release

# Install on connected device
buildozer debug deploy run
```

## Usage

### 1. Start on Phone
1. Install APK on personal phone
2. Open app
3. Grant microphone permissions
4. Note the "Tablet URL" displayed

### 2. Configure Hotspot
1. Enable Wi-Fi hotspot on phone
2. Connect work tablet to hotspot

### 3. Access from Tablet
1. Open tablet browser
2. Navigate to tablet URL (e.g., `http://192.168.43.1:5000`)
3. See the 5 clinical buckets UI

### 4. Dictate
1. Tap "START RECORDING" on phone
2. Speak naturally (clinical terminology recognized)
3. Tap "STOP" when done
4. Transcript auto-appears on tablet

### 5. Copy to EHR
1. Tap "Copy" button on each bucket
2. Paste into appropriate HCHB fields
3. Repeat for each section

### 6. Clear for Next Patient
- Tap "PURGE SESSION" on phone or tablet
- All data immediately wiped from memory

## File Structure

```
nurse_voice/
├── main.py                 # Kivy app entry point
├── server.py               # FastAPI backend + Whisper
├── templates/
│   └── index.html          # Tablet browser UI
├── buildozer.spec          # Android build config
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Security

- **Zero Persistence**: No SQLite, no files, no logs of clinical data
- **Volatile Memory**: All variables cleared on app close
- **Local Network Only**: No cloud, no internet transmission
- **Immediate Purge**: One-button instant data destruction

## Troubleshooting

### "Server not starting"
```bash
# Check if port 5000 is available
netstat -an | grep 5000

# Try a different port in server.py
uvicorn.run(app, host="0.0.0.0", port=8000)
```

### "Whisper model not loading"
```bash
# Clear cache and re-download
rm -rf ~/.cache/huggingface
```

### "Permission denied on Android"
```bash
# Check buildozer permissions in buildozer.spec
# Rebuild APK
buildozer debug
```

## License

MIT License - Free for personal and commercial use.

## Contributing

Pull requests welcome! Please read security guidelines before modifying session handling code.
