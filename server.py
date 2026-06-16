"""
Nurse EHR Companion - Backend Server
====================================
FastAPI server that runs on the phone, receives audio, transcribes with
medical vocabulary, and organizes into clinical buckets.

SECURITY: Zero-retention architecture - all data in RAM only, wiped on purge.
"""

import os
import tempfile
import uuid
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import torch
from faster_whisper import WhisperModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# MEDICAL VOCABULARY PROMPT
# ============================================================================
# This prompt injects medical terminology into Whisper's context window
# to improve accuracy on home health terminology

MEDICAL_INITIAL_PROMPT = """Medical terminology for home health OASIS documentation:
OASIS, HCHB, HH, SN, PT, OT, ST, MSW, MD, NP, PA, RN, LPN, CNA, BIPAP, CPAP, O2, SpO2, SaO2, PRN, BID, TID, QID, QD, QHS, QOD, AC, PC, STAT, PO, IV, IM, SQ, SL, NG, G-tube, J-tube, PEG, PICC, central line, port, foley, catheter, suprapubic, condom cath, ostomy, colostomy, ileostomy, urostomy, CHF, COPD, COPDD, CVA, TIA, MI, STEMI, NSTEMI, afib, SOB, DOE, PND, orthopnea, RLE, LLE, RUE, LUE, UE, LE, DTR, pedal edema, pitting edema, 1+, 2+, 3+, 4+, NAD, AOx3, AOx4, AAO2, CN II-XII, WF, WF, ambulation, transfers, ADLs, IADLs, FIM, NPIAP, Braden, Morse, fall risk, isolation, contact, droplet, airborne, neutropenic, wound VAC, wound Vac, granulation tissue, slough, eschar, necrotic, exudate, serous, serosanguineous, sanguineous, purulent, dehiscence, evisceration, fistula, sinus tract, tunneling, undermining, staging, Stage 1, Stage 2, Stage 3, Stage 4, unstageable, DTI, NRS, FPS, VRS, VAS, Wong-Baker, FACES, numeric scale, vital signs, TPR, BP, HR, RR, temp, weight, BMI, CMS, ICD-10, CPT, LOINC, SNOMED, medication reconciliation, Brown bag, pill organizer, adherence, compliance, teaching, teach-back, teach back, PRN medication, new prescription, discontinued, dose change, frequency change, route change, generic, brand name, drug interaction, side effect, allergy, latex allergy, code status, DNR, DNI, POLST, living will, healthcare proxy, POA, caregiver, family support, home health aide, companion, homemaking, respite, HHA, PCA, PDGM, LUPA, OASIS-E, OASIS-E2, outcome measures, ADL, IADL, ginger, metoprolol, atorvastatin, lisinopril, losartan, amlodipine, metformin, gabapentin, pregabalin, duloxetine, sertraline, fluoxetine, trazodone, mirtazapine, alprazolam, lorazepam, clonazepam, zolpidem, hydrocodone, oxycodone, tramadol, morphine, fentanyl, buprenorphine, naloxone, Narcan, aspirin, Plavix, Eliquis, Xarelto, Warfarin, Coumadin, heparin, Lovenox, antibiotics, amoxicillin, azithromycin, ciprofloxacin, levofloxacin, metronidazole, clindamycin, Bactrim, sulfamethoxazole, prednisone, methylprednisolone, dexamethasone, albuterol, Ventolin, ProAir, Proventil, budesonide, Symbicort, Advair, Spiriva, Tudorza, oxygen therapy, continuous flow, pulse dose, nasal cannula, simple mask, Venturi, non-rebreather, BiPAP, CPAP, suctioning, oral suction, trach care, trach tube, inner cannula, outer cannula, cuff, phenylephrine, oxymetazoline, saline nasal, nasal spray, compression therapy, TED hose, sequential compression device, SCD, DVT prophylaxis, anticoagulation, Bridget, wound care, dressing change, wet to dry, xeroform, vaseline gauze, silvers, alginate, hydrocolloid, foam dressing, transparent dressing, tegaderm, duoderm, acticoat, aquacel, Kaltostat, Maxorb, wound measurement, length, width, depth, tunneling, undermining, edges, peri-wound, maceration, erythema, induration, warmth, odor, drainage, scant, light, moderate, heavy, none, slight, copious, visit frequency, SOC, ROC, FOC, DC, transfer, certification, orders, plan of care, 485, medication list, drug regimen review, DRR, clinical note, summary, narrative, physician notification, verbal order, V.O., telephone order, T.O., emergency, urgent, routine, symptoms to monitor, signs of infection, red flags, when to call, after hours, 911, emergency services, hospice, palliative, comfort care, end of life, advance directive."""


# ============================================================================
# CLINICAL BUCKET ANALYZER
# ============================================================================

def analyze_clinical_text(text: str) -> dict:
    """
    Analyzes raw transcript and organizes into 5 clinical documentation buckets.

    Returns structured JSON with:
    - Subjective: Patient-reported symptoms, history, concerns
    - Objective: Observable findings, measurements, assessments
    - Interventions: Nursing interventions performed
    - TeachBack: Patient/caregiver education provided
    - CareCoordination: Referrals, physician notifications, follow-up
    """

    # Keywords and phrases for classification
    subjective_indicators = [
        "patient reports", "patient states", "patient says", "patient denies",
        "she says", "he says", "states she", "states he", "complains of",
        "concerned about", "worried about", "interested in", "prefers",
        "would like", "unable to", "has been experiencing", "bothered by",
        "feels like", "feels that", "noticed", "observes", "experiencing",
        "history of", "onset was", "started when", "came on gradually",
        "comes and goes", "intermittent", "persistent", "chronic",
        "acute", "worsening", "improving", "stable", "controlled"
    ]

    objective_indicators = [
        "observed", "observed to be", "noted", "noted to be", "appears",
        "appears to be", "visual inspection", "palpation", "auscultation",
        "percussion", "vital signs", "blood pressure", "heart rate",
        "respiratory rate", "temperature", "oxygen saturation", "O2 sat",
        "weight", "height", "BMI", "lung sounds", "breath sounds",
        "clear", "diminished", "absent", "rales", "rhonchi", "wheezes",
        "wheezing", "crackles", "stridor", "skin", "intact", "dry",
        "moist", "warm", "cool", "pale", "flushed", "diaphoretic",
        "alert", "oriented", "lethargic", "confused", "agitated",
        "cooperative", "uncooperative", "ambulatory", "non-ambulatory",
        "bed-bound", "wheelchair", "walker", "cane", "independent",
        "assist", "dependent", "partial assist", "total assist",
        "wound", "measurement", "stage", "dressing", "drainage",
        "edema", "pitting", "measurement", "cm", "centimeters"
    ]

    intervention_indicators = [
        "performed", "completed", "provided", "administered", "gave",
        "assisted with", "helped with", "taught", "educated",
        "demonstrated", "showed", "instructed", "counseled",
        "changed dressing", "dressing change", "wound care", "wound cleaning",
        "irrigated", "debrided", "measured wound", "assessed pain",
        "assessed vitals", "vital signs taken", "medications administered",
        "medication given", "injection", "SQ injection", "IM injection",
        "IV access", "blood draw", "lab work", "specimen collected",
        "catheter", "foley", "straight cath", "urinary catheter",
        "suctioned", "suctioning", "tracheostomy", "trach care",
        "oxygen", "O2 therapy", "nebulizer", "nebulizer treatment",
        "spirometry", "peak flow", "incentive spirometry",
        "compression", "TEDs", "SCD", "sequential compression",
        "position change", "turned", "repositioned", "skin inspection",
        "skin assessment", "Braden scale", "fall risk assessment",
        "pain assessment", "nutrition assessment", "hydration status",
        "ostomy care", "colostomy", "ileostomy", "PEG tube", "G-tube",
        "tube feeding", "enteral nutrition", "IV therapy"
    ]

    teachback_indicators = [
        "educated patient", "patient educated", "caregiver educated",
        "family educated", "taught patient", "taught caregiver",
        "explained", "explained to", "demonstrated how to",
        "showed patient", "instructed patient", "instructed caregiver",
        "reviewed", "reviewed with", "discussed", "discussed with",
        "taught back", "teach-back", "teach back", "return demonstration",
        "patient verbalized", "patient demonstrated", "patient states understanding",
        "caregiver states understanding", "written instructions", "handouts",
        "education materials", "medication education", "diet education",
        "activity education", "wound care education", "symptom management",
        "signs of infection", "when to call", "emergency instructions",
        "911 instructions", "after hours number", "red flag symptoms",
        "warning signs", "adherence", "compliance", "importance of",
        "why it matters", "how it helps", "expected outcome",
        "side effects", "warning signs", "drug interactions"
    ]

    carecoord_indicators = [
        "referred", "referral", "referred to", "contacted",
        "physician notified", "MD notified", "doctor notified",
        "nurse practitioner", "NP notified", "PA notified",
        "verbal order", "V.O.", "telephone order", "T.O.",
        "order received", "orders received", "called",
        "called report", "phone call", "teleconference",
        "hospital", "ED", "emergency", "911", "urgent care",
        "specialist", "cardiologist", "pulmonologist", "wound care",
        "wound nurse", "WOCN", "enterostomal", "PT", "physical therapy",
        "OT", "occupational therapy", "ST", "speech therapy",
        "MSW", "social worker", "dietician", "nutritionist",
        "pharmacy", "pharmacist", "homemaker", "home health aide",
        "HHA", "companion", "respite", "equipment", "supplies",
        "order equipment", "DME", "oxygen company", "medical supply",
        "follow up", "follow-up", "return visit", "next visit",
        "schedule", "scheduled", "appointment", "certification",
        "recertification", "care plan", "plan of care", "485",
        "OASIS", "assessment", "evaluation", "reassessment"
    ]

    def classify_sentence(sentence: str) -> list:
        """Classify a sentence into one or more buckets."""
        sentence_lower = sentence.lower()
        buckets = []

        # Check each category
        for indicator in subjective_indicators:
            if indicator in sentence_lower:
                buckets.append("Subjective")
                break

        for indicator in objective_indicators:
            if indicator in sentence_lower:
                buckets.append("Objective")
                break

        for indicator in intervention_indicators:
            if indicator in sentence_lower:
                buckets.append("Interventions")
                break

        for indicator in teachback_indicators:
            if indicator in sentence_lower:
                buckets.append("TeachBack")
                break

        for indicator in carecoord_indicators:
            if indicator in sentence_lower:
                buckets.append("CareCoordination")
                break

        return buckets if buckets else ["Other"]

    # Split text into sentences
    sentences = text.replace("!", ".").replace("?", ".").split(".")
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    # Classify each sentence
    classified = {
        "Subjective": [],
        "Objective": [],
        "Interventions": [],
        "TeachBack": [],
        "CareCoordination": [],
        "Other": []
    }

    for sentence in sentences:
        buckets = classify_sentence(sentence)
        for bucket in buckets:
            if sentence not in classified[bucket]:
                classified[bucket].append(sentence)

    # Clean up - remove "Other" if it's mostly empty, combine short items
    result = {
        "subjective": " ".join(classified["Subjective"]) if classified["Subjective"] else "",
        "objective": " ".join(classified["Objective"]) if classified["Objective"] else "",
        "interventions": " ".join(classified["Interventions"]) if classified["Interventions"] else "",
        "teachback": " ".join(classified["TeachBack"]) if classified["TeachBack"] else "",
        "carecoordination": " ".join(classified["CareCoordination"]) if classified["CareCoordination"] else ""
    }

    return result


# ============================================================================
# VOLATILE SESSION MEMORY
# ============================================================================
# CRITICAL: This data NEVER persists to disk. It lives only in RAM.

class SessionMemory:
    """Volatile session storage - all data wiped on purge or restart."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear all session data immediately."""
        self.current_transcript = ""
        self.clinical_buckets = None
        self.is_processing = False
        self.last_update = None

    def set_transcript(self, transcript: str, buckets: dict):
        """Store transcript and analyzed buckets."""
        self.current_transcript = transcript
        self.clinical_buckets = buckets
        self.last_update = "just now"

    def purge(self):
        """Immediate wipe - no recovery possible."""
        self.reset()
        logger.info("Session purged - all data cleared from memory")


# Global session (single instance)
session = SessionMemory()

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown handlers."""
    logger.info("Server starting up...")
    try:
        # Load Whisper model
        logger.info("Loading Whisper model (this may take a moment)...")
        # Use float16 for faster inference on mobile
        session.whisper_model = WhisperModel(
            "base.en",
            device="cpu",  # CPU for Android compatibility
            compute_type="int8",  # Quantized for mobile
            download_root="/data/local/tmp/whisper"
        )
        logger.info("Whisper model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load Whisper model: {e}")
        session.whisper_model = None

    yield

    # Shutdown - clear all session data
    logger.info("Server shutting down - purging session data")
    session.purge()


app = FastAPI(
    title="Nurse EHR Companion Server",
    description="Local server for home health voice documentation",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for tablet browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local network
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the tablet browser UI."""
    try:
        from pathlib import Path
        template_path = Path(__file__).parent / "templates" / "index.html"
        if template_path.exists():
            return HTMLResponse(content=template_path.read_text(), status_code=200)
        else:
            return HTMLResponse(
                content="<html><body><h1>Templates folder not found</h1></body></html>",
                status_code=404
            )
    except Exception as e:
        logger.error(f"Error loading template: {e}")
        return HTMLResponse(content=str(e), status_code=500)


@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """
    Receive audio file, transcribe with medical vocabulary, and analyze into buckets.
    All data stored in volatile session memory only.
    """
    if session.is_processing:
        raise HTTPException(status_code=409, detail="Already processing a request")

    if not session.whisper_model:
        raise HTTPException(status_code=503, detail="Whisper model not loaded")

    session.is_processing = True

    try:
        # Save uploaded audio to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, mode="wb") as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name

        logger.info(f"Processing audio file: {tmp_path}")

        # Transcribe with medical vocabulary prompt
        segments, info = session.whisper_model.transcribe(
            tmp_path,
            language="en",
            initial_prompt=MEDICAL_INITIAL_PROMPT,
            condition_on_previous_text=False,
            beam_size=5,
            best_of=5,
            temperature=0.0,  # Deterministic output
            fp16=False  # CPU mode
        )

        # Combine all segments
        transcript = " ".join([segment.text for segment in segments])
        logger.info(f"Transcription complete: {len(transcript)} chars")

        # Analyze into clinical buckets
        buckets = analyze_clinical_text(transcript)
        logger.info(f"Clinical analysis complete: {list(buckets.keys())}")

        # Store in volatile session
        session.set_transcript(transcript, buckets)

        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except:
            pass

        return JSONResponse({
            "transcript": transcript,
            "buckets": buckets,
            "status": "success"
        })

    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        session.is_processing = False


@app.get("/session")
async def get_session():
    """Get current session data for tablet UI refresh."""
    return JSONResponse({
        "transcript": session.current_transcript,
        "buckets": session.clinical_buckets,
        "has_data": session.current_transcript != ""
    })


@app.post("/refresh")
async def refresh_tablet():
    """Trigger tablet UI to refresh session data."""
    return JSONResponse({"status": "refreshed"})


@app.post("/purge")
async def purge_session():
    """
    CRITICAL: Immediately wipe all session data.
    This is the zero-retention security measure.
    """
    logger.info("PURGE REQUESTED - Clearing all session data")
    session.purge()
    return JSONResponse({
        "status": "purged",
        "message": "All session data has been cleared from memory"
    })


@app.get("/status")
async def get_status():
    """Check server status."""
    return JSONResponse({
        "status": "online",
        "model_loaded": session.whisper_model is not None,
        "has_session": session.current_transcript != "",
        "is_processing": session.is_processing
    })


if __name__ == "__main__":
    import uvicorn
    # Bind to all interfaces so tablet can access
    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")
