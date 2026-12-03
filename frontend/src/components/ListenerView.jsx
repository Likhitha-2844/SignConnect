import React, { useEffect, useState } from "react";
import { Headphones, Volume2, RefreshCw, Languages } from "lucide-react";
import { apiFetch, speakMultilingual } from "../api";

export default function ListenerView({
  languages,
  targetLanguage,
  onChangeLanguage,
  sharedSentence,
  sharedTranslation,
}) {
  const [recentItems, setRecentItems] = useState([]);
  const [activeOriginal, setActiveOriginal] = useState(sharedSentence || "HELLO");
  const [activeTranslation, setActiveTranslation] = useState(sharedTranslation || "");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    if (sharedSentence) setActiveOriginal(sharedSentence);
  }, [sharedSentence]);

  useEffect(() => {
    translateCurrent(activeOriginal, targetLanguage);
  }, [activeOriginal, targetLanguage]);

  useEffect(() => {
    loadFeed();
  }, []);

  async function loadFeed() {
    try {
      const data = await apiFetch("/api/conversations/");
      setRecentItems(Array.isArray(data) ? data : []);
    } catch {
      setRecentItems([]);
    }
  }

  async function translateCurrent(text, lang) {
    if (!text?.trim()) return;
    try {
      const res = await apiFetch(
        `/api/translate/?text=${encodeURIComponent(text)}&language=${encodeURIComponent(lang)}`
      );
      setActiveTranslation(res.translation || text);
      if (autoSpeak && res.translation) {
        speakMultilingual(res.translation, lang).catch(() => {});
      }
    } catch {
      setActiveTranslation(text);
    }
  }

  async function handleSpeak(text, lang) {
    setSpeaking(true);
    try {
      await speakMultilingual(text, lang);
    } finally {
      setSpeaking(false);
    }
  }

  return (
    <div>
      <div className="listener-hero">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Headphones size={24} color="#60a5fa" />
            <div>
              <h2 style={{ fontSize: 20, fontWeight: 800 }}>Listener Mode</h2>
              <p style={{ fontSize: 13, color: "#cbd5e1" }}>
                Choose your preferred language to read and hear the signer&apos;s message clearly.
              </p>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Languages size={18} color="#93c5fd" />
            <select
              className="select"
              style={{ width: 200 }}
              value={targetLanguage}
              onChange={(e) => onChangeLanguage(e.target.value)}
            >
              {(languages.length
                ? languages
                : [
                    { name: "English", native_name: "English" },
                    { name: "Hindi", native_name: "हिन्दी" },
                    { name: "Kannada", native_name: "ಕನ್ನಡ" },
                    { name: "Tamil", native_name: "தமிழ்" },
                    { name: "Telugu", native_name: "తెలుగు" },
                  ]
              ).map((l) => (
                <option key={l.name} value={l.name}>
                  {l.name} ({l.native_name})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="listener-display">
          <div style={{ fontSize: 13, color: "#93c5fd", marginBottom: 6 }}>
            TRANSLATED OUTPUT ({targetLanguage.toUpperCase()})
          </div>
          <div>{activeTranslation || "Waiting for signer input..."}</div>
          <div style={{ fontSize: 14, color: "#cbd5e1", marginTop: 10, fontWeight: 500 }}>
            Recognized ISL: <span className="mono">{activeOriginal || "-"}</span>
          </div>
        </div>

        <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <button
            className="btn btn-success"
            disabled={speaking || !activeTranslation}
            onClick={() => handleSpeak(activeTranslation, targetLanguage)}
          >
            <Volume2 size={18} /> Speak in {targetLanguage}
          </button>
          <button
            className="btn btn-ghost-light"
            disabled={speaking || !activeOriginal}
            onClick={() => handleSpeak(activeOriginal, "English")}
          >
            Speak English Original
          </button>
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, color: "#e2e8f0", cursor: "pointer" }}>
            <input type="checkbox" checked={autoSpeak} onChange={(e) => setAutoSpeak(e.target.checked)} />
            Auto-speak incoming phrases
          </label>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Recent Signed Conversations</div>
          <button className="btn btn-outline btn-sm" onClick={loadFeed}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>

        {recentItems.length === 0 ? (
          <p style={{ fontSize: 14, color: "var(--slate-500)" }}>
            No saved conversations yet. Save one from the Signer Studio or sign in to view your feed.
          </p>
        ) : (
          <div style={{ display: "grid", gap: 10 }}>
            {recentItems.slice(0, 10).map((item) => (
              <div
                key={item.id}
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: "var(--radius-md)",
                  padding: "12px 14px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 12,
                  flexWrap: "wrap",
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15 }}>{item.recognized_text}</div>
                  <div style={{ fontSize: 14, color: "var(--primary)", fontWeight: 600 }}>
                    {item.translated_text} <span className="badge badge-blue">{item.target_language}</span>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="btn btn-outline btn-sm" onClick={() => setActiveOriginal(item.recognized_text)}>
                    Display Large
                  </button>
                  <button
                    className="btn btn-success btn-sm"
                    onClick={() => handleSpeak(item.translated_text || item.recognized_text, item.target_language)}
                  >
                    <Volume2 size={14} /> Speak
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
