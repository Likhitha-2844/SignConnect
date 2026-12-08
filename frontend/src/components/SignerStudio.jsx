
import React, { useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Flag,
  Languages,
  Plus,
  Repeat,
  RotateCcw,
  Save,
  Shield,
  Sparkles,
  Trash2,
  Volume2,
  AlertTriangle,
} from "lucide-react";
import { apiFetch, speakMultilingual } from "../api";
import {
  createHandLandmarker,
  drawHandSkeleton,
  extractMirroredHands,
} from "../mediapipe";

const HOLD_DURATION_MS = 1200;
const COOLDOWN_MS = 1500;

export default function SignerStudio({
  languages,
  targetLanguage,
  onChangeLanguage,
  sharedSentence,
  sharedTranslation,
  onUpdateConversationOutput,
  onSavedConversation,
}) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const landmarkerRef = useRef(null);
  const rafRef = useRef(null);
  const inferBusyRef = useRef(false);
  const lastInferTimeRef = useRef(0);

  const holdStartRef = useRef(null);
  const lastHeldRef = useRef(null);
  const cooldownUntilRef = useRef(0);
  const autoAddRef = useRef(true);

  const [cameraOn, setCameraOn] = useState(false);
  const [mpStatus, setMpStatus] = useState("idle");
  const [handDetected, setHandDetected] = useState(false);
  const [handsLabel, setHandsLabel] = useState("No hand detected");
  const [currentLetter, setCurrentLetter] = useState("-");
  const [confidence, setConfidence] = useState(0);
  const [isConfident, setIsConfident] = useState(false);
  const [topPreds, setTopPreds] = useState([]);
  const [holdPct, setHoldPct] = useState(0);
  const [holdLabel, setHoldLabel] = useState("Hold steady to add");
  const [autoAdd, setAutoAdd] = useState(true);

  const [lowConfCandidate, setLowConfCandidate] = useState(null);
  const [sentence, setSentence] = useState(sharedSentence || "");
  const [signsSequence, setSignsSequence] = useState([]);
  const [confSamples, setConfSamples] = useState([]);
  const [translated, setTranslated] = useState(sharedTranslation || "");
  const [translating, setTranslating] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [toast, setToast] = useState(null);

  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [fbPredicted, setFbPredicted] = useState("");
  const [fbCorrected, setFbCorrected] = useState("");
  const [fbNotes, setFbNotes] = useState("");
  const [lastLandmarks, setLastLandmarks] = useState([]);

  useEffect(() => {
    autoAddRef.current = autoAdd;
  }, [autoAdd]);

  useEffect(() => {
    return () => stopCamera();
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      runTranslation(sentence, targetLanguage);
    }, 260);

    return () => clearTimeout(timer);
  }, [sentence, targetLanguage]);

  function notify(type, msg) {
    setToast({ type, msg });
    setTimeout(() => setToast(null), 3500);
  }

  async function ensureLandmarker() {
    if (landmarkerRef.current) {
      return landmarkerRef.current;
    }

    setMpStatus("loading");

    try {
      const landmarker = await createHandLandmarker();
      landmarkerRef.current = landmarker;
      setMpStatus("ready");
      return landmarker;
    } catch (err) {
      console.warn("MediaPipe browser initialization failed:", err);
      setMpStatus("fallback");
      notify("err", "MediaPipe could not load. Check the hand landmark model file.");
      return null;
    }
  }

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
        },
        audio: false,
      });

      streamRef.current = stream;

      const video = videoRef.current;
      video.srcObject = stream;
      await video.play();

      const canvas = overlayRef.current;
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;

      setCameraOn(true);

      const landmarker = await ensureLandmarker();

      if (!landmarker) {
        stopCamera();
        return;
      }

      rafRef.current = requestAnimationFrame(processLoop);
    } catch (err) {
      notify("err", "Webcam access denied or unavailable: " + err.message);
      stopCamera();
    }
  }

  function stopCamera() {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext("2d");
      ctx.clearRect(
        0,
        0,
        overlayRef.current.width,
        overlayRef.current.height
      );
    }

    setCameraOn(false);
    setHandDetected(false);
    setCurrentLetter("-");
    setConfidence(0);
    setIsConfident(false);
    setTopPreds([]);
    setHoldPct(0);
    setHoldLabel("Hold steady to add");

    holdStartRef.current = null;
    lastHeldRef.current = null;
  }

  async function processLoop(timestamp) {
    if (!streamRef.current || !videoRef.current) {
      return;
    }

    const video = videoRef.current;

    if (video.readyState >= 2 && landmarkerRef.current) {
      const results = landmarkerRef.current.detectForVideo(video, timestamp);
      const handsPayload = extractMirroredHands(results);

      if (handsPayload.length > 0) {
        drawHandSkeleton(overlayRef.current, handsPayload);

        setLastLandmarks(
          handsPayload.map((hand) => ({
            side: hand.side,
            points: hand.mirroredPoints,
          }))
        );

        const now = Date.now();

        const payload = handsPayload.map((hand) => ({
          side: hand.side,
          points: hand.mirroredPoints,
        }));

        if (
          !inferBusyRef.current &&
          now - lastInferTimeRef.current >= 120
        ) {
          inferBusyRef.current = true;
          lastInferTimeRef.current = now;

          try {
            const res = await apiFetch("/api/recognize/landmarks/", {
              method: "POST",
              body: JSON.stringify({ hands: payload }),
            });

            handlePredictionResponse(res);
          } catch (err) {
            console.warn("Landmark recognition error:", err.message);
          } finally {
            inferBusyRef.current = false;
          }
        }
      } else {
        drawHandSkeleton(overlayRef.current, []);
        setHandDetected(false);
        setHandsLabel("No hand detected");
        setHoldPct(0);
        holdStartRef.current = null;
        lastHeldRef.current = null;
      }
    }

    if (streamRef.current) {
      rafRef.current = requestAnimationFrame(processLoop);
    }
  }

  function handlePredictionResponse(res) {
    if (!res?.success || !res.hand_detected) {
      setHandDetected(false);
      return;
    }

    setHandDetected(true);

    const displayLetter =
      res.is_confident && res.stable_letter !== "Uncertain"
        ? res.stable_letter
        : res.letter || "Uncertain";

    setCurrentLetter(displayLetter);
    setConfidence(res.confidence);
    setIsConfident(res.is_confident);
    setTopPreds(res.top_predictions || []);

    setHandsLabel(
      res.hands?.length
        ? `${res.hands.join(" & ")} Hand`
        : "Hand detected"
    );

    if (res.needs_confirmation && res.letter) {
      setLowConfCandidate({
        letter: res.letter,
        confidence: res.confidence,
        top: res.top_predictions || [],
      });
    } else if (res.is_confident) {
      setLowConfCandidate(null);
    }

    const now = Date.now();

    if (now < cooldownUntilRef.current) {
      setHoldPct(0);
      setHoldLabel("Cooldown... switch gesture");
      return;
    }

    if (
      !autoAddRef.current ||
      !res.is_confident ||
      displayLetter === "Uncertain"
    ) {
      holdStartRef.current = null;
      lastHeldRef.current = null;
      setHoldPct(0);
      setHoldLabel(
        autoAddRef.current ? "Hold steady to add" : "Manual add mode"
      );
      return;
    }

    if (displayLetter !== lastHeldRef.current) {
      lastHeldRef.current = displayLetter;
      holdStartRef.current = now;
      setHoldPct(5);
      setHoldLabel(`Holding '${displayLetter}'...`);
    } else {
      const elapsed = now - (holdStartRef.current || now);
      const pct = Math.min(
        100,
        Math.round((elapsed / HOLD_DURATION_MS) * 100)
      );

      setHoldPct(pct);
      setHoldLabel(`Holding '${displayLetter}' (${pct}%)`);

      if (elapsed >= HOLD_DURATION_MS) {
        commitToken(displayLetter, res.confidence);
        holdStartRef.current = null;
        cooldownUntilRef.current = now + COOLDOWN_MS;
        setHoldPct(100);
        setHoldLabel(`Added '${displayLetter}'!`);
      }
    }
  }

  function commitToken(token, confVal = null) {
    if (!token || token === "-" || token === "Uncertain") {
      return;
    }

    setSentence((prev) => {
      if (token.length > 1) {
        const separator = prev && !prev.endsWith(" ") ? " " : "";
        return prev + separator + token + " ";
      }

      return prev + token;
    });

    setSignsSequence((prev) => [...prev, token]);

    if (confVal) {
      setConfSamples((prev) => [...prev, confVal]);
    }

    setLowConfCandidate(null);
  }

  function handleRepeat() {
    if (!sentence) return;

    const last = sentence.slice(-1);

    if (last !== " ") {
      setSentence((prev) => prev + last);
      setSignsSequence((prev) => [...prev, last]);
    }
  }

  function handleSpace() {
    if (sentence && !sentence.endsWith(" ")) {
      setSentence((prev) => prev + " ");
    }
  }

  function handleBackspace() {
    setSentence((prev) => prev.slice(0, -1));
  }

  function handleClear() {
    setSentence("");
    setTranslated("");
    setSignsSequence([]);
    setConfSamples([]);
    setLowConfCandidate(null);
    onUpdateConversationOutput?.("", "");
  }

  async function runTranslation(textVal, lang) {
    const clean = (textVal || "").trim();

    if (!clean) {
      setTranslated("");
      onUpdateConversationOutput?.("", "");
      return;
    }

    setTranslating(true);

    try {
      const data = await apiFetch(
        `/api/translate/?text=${encodeURIComponent(clean)}&language=${encodeURIComponent(lang)}`
      );

      const translation = data.translation || clean;

      setTranslated(translation);
      onUpdateConversationOutput?.(clean, translation);
    } catch {
      setTranslated(clean);
      onUpdateConversationOutput?.(clean, clean);
    } finally {
      setTranslating(false);
    }
  }

  async function handleSpeak(speakOriginal = false) {
    const textToSpeak = speakOriginal
      ? sentence.trim()
      : (translated || sentence).trim();

    const lang = speakOriginal ? "English" : targetLanguage;

    if (!textToSpeak) {
      notify("warn", "Form a word or sentence before speaking.");
      return;
    }

    setSpeaking(true);

    try {
      await speakMultilingual(textToSpeak, lang);
    } catch (err) {
      notify("err", err.message);
    } finally {
      setSpeaking(false);
    }
  }

  async function handleSaveConversation() {
    const clean = sentence.trim();

    if (!clean) {
      notify("warn", "Nothing to save yet.");
      return;
    }

    const avgConf =
      confSamples.length > 0
        ? confSamples.reduce((a, b) => a + b, 0) / confSamples.length
        : confidence || 90;

    try {
      const saved = await apiFetch("/api/conversations/", {
        method: "POST",
        body: JSON.stringify({
          recognized_text: clean,
          translated_text: translated || clean,
          target_language: targetLanguage,
          signs_sequence: signsSequence.length
            ? signsSequence
            : clean.split(""),
          avg_confidence: Number(avgConf.toFixed(1)),
          low_confidence_confirmed: Boolean(lowConfCandidate),
        }),
      });

      notify("ok", "Conversation saved to history!");
      onSavedConversation?.(saved);
    } catch (err) {
      notify("err", err.message);
    }
  }

  function openFeedbackModal() {
    setFbPredicted(currentLetter !== "-" ? currentLetter : "A");
    setFbCorrected("");
    setFbNotes("");
    setFeedbackOpen(true);
  }

  async function submitFeedback(e) {
    e.preventDefault();

    try {
      await apiFetch("/api/feedback/", {
        method: "POST",
        body: JSON.stringify({
          predicted_label: fbPredicted,
          corrected_label: fbCorrected,
          confidence: confidence || 0,
          sentence_context: sentence.trim(),
          landmarks_json: lastLandmarks,
          notes: fbNotes,
        }),
      });

      setFeedbackOpen(false);
      notify(
        "ok",
        "Correction submitted! Admin can review it."
      );
    } catch (err) {
      notify("err", err.message);
    }
  }

  const languageOptions = languages.length
    ? languages
    : [
        { name: "English", native_name: "English" },
        { name: "Hindi", native_name: "Hindi" },
        { name: "Kannada", native_name: "Kannada" },
        { name: "Tamil", native_name: "Tamil" },
        { name: "Telugu", native_name: "Telugu" },
      ];

  return (
    <div>
      <div className="privacy-banner">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Shield size={17} color="#1d4ed8" />
          <span>
            <strong>Privacy by Design:</strong> MediaPipe extracts
            21-point hand landmarks directly in your browser. Raw webcam
            video never leaves your device.
          </span>
        </div>

        <span className="badge badge-blue">
          MediaPipe:{" "}
          {mpStatus === "ready"
            ? "Browser Active"
            : mpStatus === "loading"
            ? "Initializing..."
            : mpStatus === "fallback"
            ? "Unavailable"
            : "Standby"}
        </span>
      </div>

      {toast && (
        <div
          className={`alert-banner ${toast.type}`}
          style={{ marginBottom: 16 }}
        >
          <span>{toast.msg}</span>
        </div>
      )}

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Camera size={18} color="#1d4ed8" />
              Static ISL Alphabet Recognition
            </div>

            <div
              className="hud-pill"
              style={{ background: "#0f172a" }}
            >
              <span className={`dot-live ${cameraOn ? "on" : ""}`} />
              <span>{cameraOn ? "Camera Live" : "Camera Off"}</span>
            </div>
          </div>

          <div className="camera-stage">
            <video ref={videoRef} playsInline muted />
            <canvas ref={overlayRef} />

            {!cameraOn && (
              <div className="camera-empty">
                <Camera size={46} strokeWidth={1.5} />
                <div style={{ fontWeight: 700, color: "#e2e8f0" }}>
                  Webcam Stopped
                </div>
                <div style={{ fontSize: 13 }}>
                  Click <strong>Start Camera</strong> to recognize static
                  hand alphabet signs from A to Z.
                </div>
              </div>
            )}

            {cameraOn && (
              <div className="hud-row">
                <div className="hud-pill">
                  <span>Sign:</span>
                  <strong style={{ color: "#60a5fa", fontSize: 15 }}>
                    {currentLetter}
                  </strong>
                </div>

                <div className="hud-pill">
                  <span>Confidence:</span>
                  <strong
                    style={{
                      color: isConfident ? "#34d399" : "#fbbf24",
                    }}
                  >
                    {confidence}%
                  </strong>
                </div>
              </div>
            )}
          </div>

          <div
            style={{
              marginTop: 14,
              padding: 12,
              background: "var(--slate-50)",
              borderRadius: 10,
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 8 }}>
              Recognition Model
            </div>

            <div style={{ fontSize: 13, color: "var(--slate-600)" }}>
              Static Alphabet Recognition using an MLP model to recognize
              hand signs from A to Z.
            </div>
          </div>

          <div
            style={{
              display: "flex",
              gap: 10,
              marginTop: 14,
              flexWrap: "wrap",
            }}
          >
            <button
              className="btn btn-primary"
              onClick={startCamera}
              disabled={cameraOn}
            >
              <Camera size={16} /> Start Camera
            </button>

            <button
              className="btn btn-danger"
              onClick={stopCamera}
              disabled={!cameraOn}
            >
              <CameraOff size={16} /> Stop Camera
            </button>

            <button
              className="btn btn-outline"
              onClick={openFeedbackModal}
            >
              <Flag size={15} /> Report / Correct Sign
            </button>
          </div>

          <div className="stat-grid">
            <div className="stat-tile">
              <div className="stat-label">Recognized</div>
              <div
                className="stat-val mono"
                style={{
                  color: isConfident ? "var(--primary)" : "var(--amber)",
                }}
              >
                {currentLetter}
              </div>
              <div className="stat-sub">
                {handDetected ? handsLabel : "No hand"}
              </div>
            </div>

            <div className="stat-tile">
              <div className="stat-label">Confidence</div>
              <div
                className="stat-val mono"
                style={{
                  color: isConfident ? "var(--emerald)" : "var(--amber)",
                }}
              >
                {confidence}%
              </div>
              <div className="stat-sub">Threshold: 65%</div>
            </div>
          </div>

          {topPreds.length > 0 && (
            <div
              style={{
                display: "flex",
                gap: 8,
                marginTop: 12,
                flexWrap: "wrap",
                alignItems: "center",
              }}
            >
              <span className="stat-label" style={{ margin: 0 }}>
                Top Candidates:
              </span>

              {topPreds.map((prediction) => (
                <button
                  key={prediction.letter || prediction.label}
                  type="button"
                  className="btn btn-outline btn-sm"
                  onClick={() =>
                    commitToken(
                      prediction.letter || prediction.label,
                      prediction.confidence
                    )
                  }
                >
                  <strong>
                    {prediction.letter || prediction.label}
                  </strong>{" "}
                  ({prediction.confidence}%)
                </button>
              ))}
            </div>
          )}

          {lowConfCandidate && (
            <div className="alert-banner warn" style={{ marginTop: 12 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <AlertTriangle size={17} />
                <span>
                  Low confidence for{" "}
                  <strong>&apos;{lowConfCandidate.letter}&apos;</strong>{" "}
                  ({lowConfCandidate.confidence}%). Confirm to add?
                </span>
              </div>

              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="btn btn-amber btn-sm"
                  onClick={() =>
                    commitToken(
                      lowConfCandidate.letter,
                      lowConfCandidate.confidence
                    )
                  }
                >
                  <CheckCircle2 size={14} /> Confirm
                </button>

                <button
                  className="btn btn-outline btn-sm"
                  onClick={() => setLowConfCandidate(null)}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          <div style={{ marginTop: 14 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 12,
                fontWeight: 600,
                color: "var(--slate-600)",
              }}
            >
              <span>GESTURE HOLD STABILITY (1.2s AUTO-ADD)</span>
              <span>{holdLabel}</span>
            </div>

            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${holdPct}%` }}
              />
            </div>
          </div>
        </div>

        <div style={{ display: "grid", gap: 18 }}>
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <Sparkles size={18} color="#1d4ed8" />
                Sentence Builder
              </div>

              <span className="badge badge-slate">
                {sentence.length} chars
              </span>
            </div>

            <div className="sentence-box">
              {sentence || (
                <span
                  style={{
                    color: "#94a3b8",
                    fontWeight: 500,
                    fontSize: 15,
                    fontFamily: "inherit",
                  }}
                >
                  Recognized letters appear here...
                </span>
              )}
            </div>

            <div
              style={{
                display: "flex",
                gap: 8,
                flexWrap: "wrap",
                marginTop: 12,
              }}
            >
              <button
                className="btn btn-primary btn-sm"
                onClick={() => commitToken(currentLetter, confidence)}
              >
                <Plus size={14} /> Add Letter
              </button>

              <button
                className="btn btn-outline btn-sm"
                onClick={handleRepeat}
              >
                <Repeat size={14} /> Repeat
              </button>

              <button
                className="btn btn-outline btn-sm"
                onClick={handleSpace}
              >
                Space
              </button>

              <button
                className="btn btn-outline btn-sm"
                onClick={handleBackspace}
              >
                <RotateCcw size={14} /> Backspace
              </button>

              <button
                className="btn btn-danger btn-sm"
                onClick={handleClear}
              >
                <Trash2 size={14} /> Clear
              </button>
            </div>

            <div
              style={{
                marginTop: 12,
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                flexWrap: "wrap",
              }}
            >
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  fontSize: 13,
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={autoAdd}
                  onChange={(e) => setAutoAdd(e.target.checked)}
                />
                <span>Auto-add when gesture is held for 1.2s</span>
              </label>

              <button
                className="btn btn-outline btn-sm"
                onClick={handleSaveConversation}
              >
                <Save size={14} /> Save to History
              </button>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <Languages size={18} color="#1d4ed8" />
                Multilingual Translation &amp; Speech
              </div>
            </div>

            <div style={{ display: "flex", gap: 10, marginBottom: 12 }}>
              <select
                className="select"
                value={targetLanguage}
                onChange={(e) => onChangeLanguage(e.target.value)}
              >
                {languageOptions.map((language) => (
                  <option key={language.name} value={language.name}>
                    {language.name} ({language.native_name})
                  </option>
                ))}
              </select>

              <button
                className="btn btn-outline"
                onClick={() => runTranslation(sentence, targetLanguage)}
              >
                Translate
              </button>
            </div>

            <div className="translated-output">
              {translating ? (
                <span style={{ fontSize: 16, color: "#64748b" }}>
                  Translating...
                </span>
              ) : translated ? (
                translated
              ) : (
                <span
                  style={{
                    fontSize: 16,
                    fontWeight: 500,
                    color: "#64748b",
                  }}
                >
                  Translated text in {targetLanguage} will appear here...
                </span>
              )}
            </div>

            <div
              style={{
                display: "flex",
                gap: 10,
                marginTop: 14,
                flexWrap: "wrap",
              }}
            >
              <button
                className="btn btn-success"
                style={{ flex: 1 }}
                disabled={speaking}
                onClick={() => handleSpeak(false)}
              >
                <Volume2 size={17} />{" "}
                {speaking
                  ? "Generating Speech..."
                  : `Speak in ${targetLanguage}`}
              </button>

              <button
                className="btn btn-outline"
                disabled={speaking}
                onClick={() => handleSpeak(true)}
              >
                Speak English
              </button>
            </div>
          </div>
        </div>
      </div>

      {feedbackOpen && (
        <div className="modal-backdrop">
          <div className="modal-card">
            <div className="card-header">
              <div className="card-title">
                <Flag size={18} color="#d97706" />
                Correct Wrong Prediction
              </div>

              <button
                className="btn btn-outline btn-sm"
                onClick={() => setFeedbackOpen(false)}
              >
                Close
              </button>
            </div>

            <p
              style={{
                fontSize: 13,
                color: "var(--slate-600)",
                marginBottom: 14,
              }}
            >
              Submit corrected alphabet labels so administrators can
              review the sample.
            </p>

            <form
              onSubmit={submitFeedback}
              style={{ display: "grid", gap: 12 }}
            >
              <div>
                <label className="form-label">
                  Model Predicted Letter
                </label>

                <input
                  className="input"
                  required
                  value={fbPredicted}
                  onChange={(e) =>
                    setFbPredicted(e.target.value.toUpperCase())
                  }
                />
              </div>

              <div>
                <label className="form-label">
                  Correct ISL Alphabet Letter
                </label>

                <input
                  className="input"
                  required
                  maxLength={1}
                  pattern="[A-Za-z]"
                  placeholder="Enter A to Z"
                  value={fbCorrected}
                  onChange={(e) =>
                    setFbCorrected(e.target.value.toUpperCase())
                  }
                />
              </div>

              <div>
                <label className="form-label">
                  Notes (Lighting / Hand Position)
                </label>

                <textarea
                  className="textarea"
                  rows={3}
                  value={fbNotes}
                  onChange={(e) => setFbNotes(e.target.value)}
                  placeholder="Optional context to help model improvement..."
                />
              </div>

              <button className="btn btn-primary" type="submit">
                Submit Correction
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
