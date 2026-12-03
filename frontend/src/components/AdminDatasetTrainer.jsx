import React, { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Cpu, Database, Plus, Trash2, Zap } from "lucide-react";
import { apiFetch } from "../api";
import { createHandLandmarker, drawHandSkeleton, extractMirroredHands } from "../mediapipe";

const ALPHABET_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

export default function AdminDatasetTrainer({ vocabulary, onTrained, onError, onNotice }) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const landmarkerRef = useRef(null);
  const rafRef = useRef(null);
  const latestHandsRef = useRef([]);

  const [datasetInfo, setDatasetInfo] = useState(null);
  const [selectedLabel, setSelectedLabel] = useState("A");
  const [customLabel, setCustomLabel] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [mpStatus, setMpStatus] = useState("idle");
  const [handsLabel, setHandsLabel] = useState("No hand detected");
  const [capturing, setCapturing] = useState(false);
  const [training, setTraining] = useState(false);
  const [epochs, setEpochs] = useState(220);
  const [lastTrainResult, setLastTrainResult] = useState(null);

  // Separate BiLSTM dataset and training state
  const [bilstmInfo, setBilstmInfo] = useState(null);
  const [bilstmRecording, setBilstmRecording] = useState(false);
  const [bilstmTraining, setBilstmTraining] = useState(false);
  const [bilstmResult, setBilstmResult] = useState(null);

  useEffect(() => {
    loadDatasetSummary();
    loadBilstmSummary();
    return () => stopCamera();
  }, []);

  async function loadDatasetSummary() {
    try {
      const data = await apiFetch("/api/admin/dataset/");
      setDatasetInfo(data);
    } catch (err) {
      onError?.(err.message);
    }
  }

  async function loadBilstmSummary() {
    try {
      const data = await apiFetch("/api/admin/bilstm/dataset/");
      setBilstmInfo(data);
    } catch (err) {
      onError?.("BiLSTM dataset: " + err.message);
    }
  }

  const activeLabel = (customLabel.trim() || selectedLabel).toUpperCase();

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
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
      if (!landmarkerRef.current) {
        setMpStatus("loading");
        try {
          landmarkerRef.current = await createHandLandmarker();
          setMpStatus("ready");
        } catch (err) {
          setMpStatus("error");
          onError?.("MediaPipe failed to initialize: " + err.message);
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      onError?.("Webcam unavailable: " + err.message);
    }
  }

  function stopCamera() {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext("2d");
      ctx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    }
    latestHandsRef.current = [];
    setCameraOn(false);
    setHandsLabel("No hand detected");
  }

  function loop(timestamp) {
    if (!streamRef.current || !videoRef.current) return;
    const video = videoRef.current;
    if (video.readyState >= 2 && landmarkerRef.current) {
      const results = landmarkerRef.current.detectForVideo(video, timestamp);
      const handsPayload = extractMirroredHands(results);
      if (handsPayload.length > 0) {
        drawHandSkeleton(overlayRef.current, handsPayload);
        latestHandsRef.current = handsPayload.map((h) => ({ side: h.side, points: h.mirroredPoints }));
        setHandsLabel(handsPayload.map((h) => h.side).join(" & ") + " Hand");
      } else {
        drawHandSkeleton(overlayRef.current, []);
        latestHandsRef.current = [];
        setHandsLabel("No hand detected");
      }
    }
    rafRef.current = requestAnimationFrame(loop);
  }

  async function captureSamples(count) {
    if (!activeLabel) {
      onError?.("Select or enter a sign label first.");
      return;
    }
    if (!cameraOn) {
      onError?.("Start the webcam before capturing samples.");
      return;
    }
    setCapturing(true);
    try {
      const collected = [];
      for (let i = 0; i < count; i++) {
        if (latestHandsRef.current.length > 0) {
          collected.push({ hands: latestHandsRef.current });
        }
        if (i < count - 1) {
          await new Promise((r) => setTimeout(r, 130));
        }
      }
      if (collected.length === 0) {
        onError?.("No hand detected in frame. Position your hand clearly in view.");
        return;
      }
      const res = await apiFetch("/api/admin/dataset/sample/", {
        method: "POST",
        body: JSON.stringify({ label: activeLabel, samples: collected }),
      });
      onNotice?.(`Saved ${res.added} sample(s) for '${res.label}' (total: ${res.samples}).`);
      await loadDatasetSummary();
      onTrained?.();
    } catch (err) {
      onError?.(err.message);
    } finally {
      setCapturing(false);
    }
  }

  async function handleTrainModel() {
    setTraining(true);
    try {
      const res = await apiFetch("/api/admin/dataset/train/", {
        method: "POST",
        body: JSON.stringify({ epochs: Number(epochs) || 220 }),
      });
      setLastTrainResult(res);
      onNotice?.(
        `Model retrained (${res.metrics.classes_count} classes, ${res.metrics.total_samples} samples) â€” Test Acc: ${res.metrics.test_accuracy}%`
      );
      await loadDatasetSummary();
      onTrained?.();
    } catch (err) {
      onError?.(err.message);
    } finally {
      setTraining(false);
    }
  }

  async function deleteClassDataset(label) {
    try {
      await apiFetch(`/api/admin/dataset/${encodeURIComponent(label)}/`, {
        method: "DELETE",
      });
      onNotice?.(`Removed dataset samples for '${label}'.`);
      await loadDatasetSummary();
      onTrained?.();
    } catch (err) {
      onError?.(err.message);
    }
  }

  // Record 30 consecutive webcam frames for one dynamic sign.
  async function captureBilstmSequence() {
    if (!activeLabel) {
      onError?.("Select or enter a sign label first.");
      return;
    }

    if (!cameraOn) {
      onError?.("Start the webcam before recording a sequence.");
      return;
    }

    if (bilstmRecording || bilstmTraining) return;

    setBilstmRecording(true);

    try {
      const frames = [];

      for (let i = 0; i < 30; i++) {
        const hands = latestHandsRef.current;

        if (!hands || hands.length === 0) {
          throw new Error(
            `No hand detected at frame ${i + 1}. Please try recording again.`
          );
        }

        frames.push({
          hands: hands.map((hand) => ({
            side: hand.side,
            points: hand.points.map((point) => ({
              x: point.x,
              y: point.y,
              z: point.z,
            })),
          })),
        });

        if (i < 29) {
          await new Promise((resolve) => setTimeout(resolve, 100));
        }
      }

      const result = await apiFetch("/api/admin/bilstm/sequences/", {
        method: "POST",
        body: JSON.stringify({
          label: activeLabel,
          frames,
        }),
      });

      onNotice?.(
        `Saved one BiLSTM sequence for '${result.label}'. Total: ${result.total_sequences}.`
      );

      await loadBilstmSummary();
    } catch (err) {
      onError?.(err.message);
    } finally {
      setBilstmRecording(false);
    }
  }

  async function handleTrainBilstm() {
    if (bilstmTraining || bilstmRecording) return;

    setBilstmTraining(true);
    setBilstmResult(null);

    try {
      const result = await apiFetch("/api/admin/bilstm/train/", {
        method: "POST",
        body: JSON.stringify({
          epochs: 40,
          batch_size: 16,
        }),
      });

      setBilstmResult(result);

      const accuracy = (result.test_accuracy * 100).toFixed(2);

      onNotice?.(
        `BiLSTM training completed. Held-out test accuracy: ${accuracy}%.`
      );

      await loadBilstmSummary();
    } catch (err) {
      onError?.(err.message);
    } finally {
      setBilstmTraining(false);
    }
  }

  async function deleteBilstmDataset(label) {
    const confirmed = window.confirm(
      `Delete all BiLSTM recordings for '${label}'? This will not delete MLP samples.`
    );

    if (!confirmed) return;

    try {
      await apiFetch(
        `/api/admin/bilstm/dataset/${encodeURIComponent(label)}/`,
        { method: "DELETE" }
      );

      onNotice?.(`Deleted BiLSTM recordings for '${label}'.`);
      await loadBilstmSummary();
    } catch (err) {
      onError?.(err.message);
    }
  }

  const labelChoices = Array.from(
    new Set([
      ...ALPHABET_LABELS,
      ...(vocabulary || []).map((v) => v.label),
      ...((datasetInfo?.datasets || []).map((d) => d.label)),
    ])
  );

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Camera size={18} color="#1d4ed8" /> Admin Webcam Dataset Capture
            </div>
            <span className={`badge ${mpStatus === "ready" ? "badge-green" : "badge-slate"}`}>
              {handsLabel}
            </span>
          </div>

          <div className="camera-stage" style={{ minHeight: 280, marginBottom: 12 }}>
            <video ref={videoRef} playsInline muted style={{ display: cameraOn ? "block" : "none" }} />
            <canvas ref={overlayRef} style={{ display: cameraOn ? "block" : "none" }} />
            {!cameraOn && (
              <div style={{ textAlign: "center", padding: 30, color: "#94a3b8" }}>
                <CameraOff size={36} style={{ marginBottom: 8, opacity: 0.7 }} />
                <div style={{ fontSize: 13 }}>Start camera to record live hand landmarks into the dataset</div>
              </div>
            )}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 12 }}>
            <div>
              <label className="form-label">Select Existing Sign</label>
              <select
                className="select"
                value={selectedLabel}
                onChange={(e) => {
                  setSelectedLabel(e.target.value);
                  setCustomLabel("");
                }}
              >
                {labelChoices.map((lbl) => (
                  <option key={lbl} value={lbl}>
                    {lbl}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="form-label">Or New Custom Label</label>
              <input
                className="input"
                placeholder="e.g. NAMASTE"
                value={customLabel}
                onChange={(e) => setCustomLabel(e.target.value.toUpperCase())}
              />
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {!cameraOn ? (
              <button className="btn btn-success btn-sm" onClick={startCamera}>
                <Camera size={14} /> Start Camera
              </button>
            ) : (
              <button className="btn btn-danger btn-sm" onClick={stopCamera}>
                <CameraOff size={14} /> Stop Camera
              </button>
            )}
            <button
              className="btn btn-primary btn-sm"
              disabled={!cameraOn || capturing}
              onClick={() => captureSamples(1)}
            >
              <Plus size={14} /> Capture Sample ({activeLabel})
            </button>
            <button
              className="btn btn-outline btn-sm"
              disabled={!cameraOn || capturing}
              onClick={() => captureSamples(10)}
            >
              <Zap size={14} /> {capturing ? "Capturing..." : `Burst 10 (${activeLabel})`}
            </button>
          </div>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div className="card-title">
              <Cpu size={18} color="#059669" /> Model Training &amp; Live Reload
            </div>
            <span className="badge badge-blue">
              Mode: {datasetInfo?.backend_mode || "loading"}
            </span>
          </div>

          <p style={{ fontSize: 13, color: "var(--slate-600)", lineHeight: 1.5 }}>
            Only administrators can capture samples and retrain the neural network. Training uses all CSV files in{" "}
            <span className="mono">dataset/</span>, exports <span className="mono">alphabet_weights.npz</span> and{" "}
            <span className="mono">confusion_matrix.csv</span>, and hot-reloads the live recognition engine immediately.
          </p>

          <div className="stat-grid-2" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div style={{ padding: 12, borderRadius: 10, background: "var(--slate-50)", border: "1px solid var(--slate-200)" }}>
              <div className="stat-label">Dataset Classes</div>
              <div className="stat-val mono">{datasetInfo?.datasets?.length ?? "-"}</div>
            </div>
            <div style={{ padding: 12, borderRadius: 10, background: "var(--slate-50)", border: "1px solid var(--slate-200)" }}>
              <div className="stat-label">Total Samples</div>
              <div className="stat-val mono">{datasetInfo?.total_samples ?? "-"}</div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 10, alignItems: "end" }}>
            <div style={{ width: 140 }}>
              <label className="form-label">Training Epochs</label>
              <input
                type="number"
                min={20}
                max={500}
                className="input"
                value={epochs}
                onChange={(e) => setEpochs(e.target.value)}
              />
            </div>
            <button
              className="btn btn-success"
              style={{ flex: 1 }}
              disabled={training}
              onClick={handleTrainModel}
            >
              <Cpu size={16} /> {training ? "Training Neural Network..." : "Train Model & Update Engine"}
            </button>
          </div>

          {lastTrainResult && (
            <div className="alert-banner ok" style={{ marginTop: 4 }}>
              <div>
                <strong>Training Complete ({lastTrainResult.backend_mode}):</strong>{" "}
                Test Acc <span className="mono">{lastTrainResult.metrics.test_accuracy}%</span> &bull; Full Acc{" "}
                <span className="mono">{lastTrainResult.metrics.full_accuracy}%</span> across{" "}
                {lastTrainResult.metrics.classes_count} classes ({lastTrainResult.metrics.total_samples} samples).
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Zap size={18} color="#7c3aed" /> BiLSTM Dynamic Sign Dataset
          </div>
          <span className="badge badge-blue">
            {bilstmInfo?.total_sequences ?? 0} recordings
          </span>
        </div>

        <p style={{ fontSize: 13, color: "var(--slate-600)", lineHeight: 1.6 }}>
          Record real dynamic signs using 30 consecutive webcam frames.
          Each recording contains 30 frames with 126 landmark features per frame.
          These recordings are stored separately from the MLP CSV dataset.
        </p>

        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
          <button
            className="btn btn-primary"
            disabled={!cameraOn || bilstmRecording || bilstmTraining}
            onClick={captureBilstmSequence}
          >
            <Camera size={15} />
            {bilstmRecording ? "Recording 30 Frames..." : `Record BiLSTM Sequence (${activeLabel})`}
          </button>

          <button
            className="btn btn-success"
            disabled={bilstmTraining || bilstmRecording}
            onClick={handleTrainBilstm}
          >
            <Cpu size={15} />
            {bilstmTraining ? "Training BiLSTM..." : "Train BiLSTM Model"}
          </button>

          <button
            className="btn btn-outline btn-sm"
            onClick={loadBilstmSummary}
          >
            Refresh Dataset
          </button>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Sign Label</th>
                <th>Valid Recordings</th>
                <th>Invalid Files</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {(bilstmInfo?.datasets || []).length === 0 ? (
                <tr>
                  <td colSpan="4" style={{ textAlign: "center", padding: 18 }}>
                    No BiLSTM recordings yet. Start the webcam and record a sequence.
                  </td>
                </tr>
              ) : (
                (bilstmInfo?.datasets || []).map((row) => (
                  <tr key={row.label}>
                    <td className="mono" style={{ fontWeight: 800 }}>
                      {row.label}
                    </td>
                    <td>
                      <span className="badge badge-blue">
                        {row.sequences} recordings
                      </span>
                    </td>
                    <td>{row.invalid_sequences}</td>
                    <td>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          className="btn btn-outline btn-sm"
                          onClick={() => {
                            setSelectedLabel(row.label);
                            setCustomLabel("");
                          }}
                        >
                          Select
                        </button>
                        <button
                          className="btn btn-danger btn-sm"
                          disabled={bilstmRecording || bilstmTraining}
                          onClick={() => deleteBilstmDataset(row.label)}
                          title="Delete only this BiLSTM dataset"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {bilstmResult && (
          <div className="alert-banner ok" style={{ marginTop: 14 }}>
            <strong>BiLSTM training completed.</strong>
            <div style={{ fontSize: 13, marginTop: 5 }}>
              Held-out test accuracy:{" "}
              {(bilstmResult.test_accuracy * 100).toFixed(2)}%
              {" "} | Training recordings: {bilstmResult.training_sequences}
              {" "} | Testing recordings: {bilstmResult.testing_sequences}
            </div>
            <div style={{ fontSize: 12, marginTop: 4 }}>
              Labels: {bilstmResult.labels.join(", ")}
            </div>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Database size={18} color="#1d4ed8" /> Training Dataset Classes ({datasetInfo?.datasets?.length || 0})
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Sign Label</th>
                <th>CSV Samples</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {(datasetInfo?.datasets || []).map((row) => (
                <tr key={row.label}>
                  <td className="mono" style={{ fontWeight: 800 }}>{row.label}</td>
                  <td>
                    <span className="badge badge-blue">{row.samples} samples</span>
                  </td>
                  <td>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn btn-outline btn-sm"
                        onClick={() => {
                          setSelectedLabel(row.label);
                          setCustomLabel("");
                        }}
                      >
                        Select to Capture
                      </button>
                      <button
                        className="btn btn-danger btn-sm"
                        onClick={() => deleteClassDataset(row.label)}
                        title="Delete CSV samples for this class"
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

