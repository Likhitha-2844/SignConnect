
import React, { useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Check,
  Cpu,
  Download,
  Flag,
  Globe,
  Plus,
  Trash2,
  Users,
  X,
} from "lucide-react";
import { apiFetch, getStoredAuth } from "../api";
import AdminDatasetTrainer from "./AdminDatasetTrainer";

export default function AdminDashboard({ onRefreshShared }) {
  const [tab, setTab] = useState("reports");
  const [reports, setReports] = useState(null);
  const [feedback, setFeedback] = useState([]);
  const [vocabulary, setVocabulary] = useState([]);
  const [languages, setLanguages] = useState([]);
  const [users, setUsers] = useState([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const [newSign, setNewSign] = useState({
    label: "",
    category: "word",
    hand_type: "two-handed",
    description: "",
    sample_count: 20,
  });

  const [newLang, setNewLang] = useState({
    name: "",
    code: "",
    native_name: "",
    speech_locale: "en-IN",
  });

  useEffect(() => {
    loadAll();
  }, []);

  async function loadAll() {
    setError("");

    try {
      const [rep, fb, voc, langs, usr] = await Promise.all([
        apiFetch("/api/admin/reports/"),
        apiFetch("/api/feedback/"),
        apiFetch("/api/vocabulary/?include_inactive=1"),
        apiFetch("/api/languages/"),
        apiFetch("/api/admin/users/"),
      ]);

      setReports(rep);
      setFeedback(fb);
      setVocabulary(voc);
      setLanguages(langs);
      setUsers(usr);
    } catch (err) {
      setError(err.message);
    }
  }

  function flash(msg) {
    setNotice(msg);
    setTimeout(() => setNotice(""), 3000);
  }

  async function downloadReport(fmt) {
    try {
      const { token } = getStoredAuth();

      const res = await fetch(
        `/api/admin/reports/download/?export=${fmt}`,
        {
          headers: token
            ? { Authorization: `Bearer ${token}` }
            : {},
        }
      );

      if (!res.ok) throw new Error("Download failed");

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");

      a.href = url;
      a.download = `isl_accuracy_report.${fmt}`;

      document.body.appendChild(a);
      a.click();
      a.remove();

      URL.revokeObjectURL(url);

      flash(`Downloaded isl_accuracy_report.${fmt}`);
    } catch (err) {
      setError(err.message);
    }
  }

  async function reviewFeedback(id, statusVal) {
    try {
      const updated = await apiFetch(`/api/feedback/${id}/`, {
        method: "PATCH",
        body: JSON.stringify({ status: statusVal }),
      });

      setFeedback((prev) =>
        prev.map((f) => (f.id === id ? updated : f))
      );

      flash(`Feedback #${id} marked ${statusVal}.`);
      loadAll();
    } catch (err) {
      setError(err.message);
    }
  }

  async function addVocab(e) {
    e.preventDefault();

    try {
      const created = await apiFetch("/api/vocabulary/", {
        method: "POST",
        body: JSON.stringify({
          ...newSign,
          label: newSign.label.toUpperCase(),
        }),
      });

      setVocabulary((prev) => [created, ...prev]);

      setNewSign({
        label: "",
        category: "word",
        hand_type: "two-handed",
        description: "",
        sample_count: 20,
      });

      flash(`Added sign '${created.label}'.`);
      onRefreshShared?.();
    } catch (err) {
      setError(err.message);
    }
  }

  async function toggleVocab(entry) {
    try {
      const updated = await apiFetch(
        `/api/vocabulary/${entry.id}/`,
        {
          method: "PATCH",
          body: JSON.stringify({
            is_active: !entry.is_active,
          }),
        }
      );

      setVocabulary((prev) =>
        prev.map((v) => (v.id === entry.id ? updated : v))
      );
    } catch (err) {
      setError(err.message);
    }
  }

  async function deleteVocab(id) {
    try {
      await apiFetch(`/api/vocabulary/${id}/`, {
        method: "DELETE",
      });

      setVocabulary((prev) =>
        prev.filter((v) => v.id !== id)
      );

      flash("Vocabulary entry deleted.");
    } catch (err) {
      setError(err.message);
    }
  }

  async function addLanguage(e) {
    e.preventDefault();

    try {
      const created = await apiFetch("/api/languages/", {
        method: "POST",
        body: JSON.stringify(newLang),
      });

      setLanguages((prev) => [...prev, created]);

      setNewLang({
        name: "",
        code: "",
        native_name: "",
        speech_locale: "en-IN",
      });

      flash(`Language '${created.name}' added.`);
      onRefreshShared?.();
    } catch (err) {
      setError(err.message);
    }
  }

  async function toggleLanguage(lang) {
    try {
      const updated = await apiFetch(
        `/api/languages/${lang.id}/`,
        {
          method: "PATCH",
          body: JSON.stringify({
            is_active: !lang.is_active,
          }),
        }
      );

      setLanguages((prev) =>
        prev.map((l) => (l.id === lang.id ? updated : l))
      );

      onRefreshShared?.();
    } catch (err) {
      setError(err.message);
    }
  }

  async function updateUser(u, patch) {
    try {
      const updated = await apiFetch(
        `/api/admin/users/${u.id}/`,
        {
          method: "PATCH",
          body: JSON.stringify(patch),
        }
      );

      setUsers((prev) =>
        prev.map((x) => (x.id === u.id ? updated : x))
      );

      flash(`Updated user '${u.username}'.`);
    } catch (err) {
      setError(err.message);
    }
  }

  const ev = reports?.model_evaluation;
  const us = reports?.usage_summary;

  return (
    <div>
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <h2
              style={{
                fontSize: 19,
                fontWeight: 800,
                color: "var(--navy)",
              }}
            >
              Admin Control Center
            </h2>

            <p
              style={{
                fontSize: 13,
                color: "var(--slate-500)",
              }}
            >
              Manage ISL vocabulary, languages, user feedback
              corrections, roles, and downloadable accuracy reports.
            </p>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => downloadReport("csv")}
            >
              <Download size={14} /> Download CSV Report
            </button>

            <button
              className="btn btn-outline btn-sm"
              onClick={() => downloadReport("json")}
            >
              <Download size={14} /> Download JSON
            </button>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: 8,
            marginTop: 14,
            flexWrap: "wrap",
          }}
        >
          <button
            className={`btn btn-sm ${
              tab === "reports" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("reports")}
          >
            <BarChart3 size={14} /> Accuracy &amp; Usage Reports
          </button>

          <button
            className={`btn btn-sm ${
              tab === "training" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("training")}
          >
            <Cpu size={14} /> Dataset &amp; Training
          </button>

          <button
            className={`btn btn-sm ${
              tab === "feedback" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("feedback")}
          >
            <Flag size={14} /> Feedback Review (
            {feedback.filter((f) => f.status === "pending").length} pending)
          </button>

          <button
            className={`btn btn-sm ${
              tab === "vocabulary" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("vocabulary")}
          >
            <BookOpen size={14} /> Sign Vocabulary ({vocabulary.length})
          </button>

          <button
            className={`btn btn-sm ${
              tab === "languages" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("languages")}
          >
            <Globe size={14} /> Languages ({languages.length})
          </button>

          <button
            className={`btn btn-sm ${
              tab === "users" ? "btn-primary" : "btn-outline"
            }`}
            onClick={() => setTab("users")}
          >
            <Users size={14} /> Users ({users.length})
          </button>
        </div>
      </div>

      {error && (
        <div className="alert-banner err" style={{ marginBottom: 14 }}>
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div className="alert-banner ok" style={{ marginBottom: 14 }}>
          <span>{notice}</span>
        </div>
      )}

      {tab === "reports" && reports && ev && us && (
        <div>
          <div className="stat-grid-4">
            <div className="card">
              <div className="stat-label">Dataset Accuracy</div>
              <div
                className="stat-val mono"
                style={{ color: "var(--emerald)" }}
              >
                {ev.overall_accuracy}%
              </div>
              <div className="stat-sub">
                {ev.correct_predictions}/{ev.total_samples} A–Z samples
              </div>
            </div>

            <div className="card">
              <div className="stat-label">Macro F1-Score</div>
              <div
                className="stat-val mono"
                style={{ color: "var(--primary)" }}
              >
                {ev.macro_f1}%
              </div>
              <div className="stat-sub">26 ISL classes</div>
            </div>

            <div className="card">
              <div className="stat-label">Conversations Logged</div>
              <div className="stat-val mono">
                {us.total_conversations}
              </div>
              <div className="stat-sub">
                Avg live conf: {us.avg_live_confidence}%
              </div>
            </div>

            <div className="card">
              <div className="stat-label">Active Vocabulary</div>
              <div className="stat-val mono">
                {us.vocabulary_active}/{us.vocabulary_total}
              </div>
              <div className="stat-sub">
                {us.total_feedback} feedback submissions
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 18 }}>
            <div className="card">
              <div className="card-title" style={{ marginBottom: 10 }}>
                Language Usage Distribution
              </div>

              {us.language_breakdown.length === 0 ? (
                <p style={{ fontSize: 13, color: "var(--slate-500)" }}>
                  No conversations logged yet.
                </p>
              ) : (
                <div style={{ display: "grid", gap: 10 }}>
                  {us.language_breakdown.map((row) => (
                    <div key={row.target_language}>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          fontSize: 13,
                          fontWeight: 600,
                        }}
                      >
                        <span>{row.target_language}</span>
                        <span>{row.count} sessions</span>
                      </div>

                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(
                              100,
                              (row.count /
                                Math.max(us.total_conversations, 1)) *
                                100
                            )}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-title" style={{ marginBottom: 10 }}>
                Observed Model Confusion Pairs
              </div>

              {ev.confusion_pairs.length === 0 ? (
                <p style={{ fontSize: 13, color: "var(--slate-500)" }}>
                  Zero confusion pairs observed.
                </p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Actual Sign</th>
                        <th>Predicted As</th>
                        <th>Count</th>
                      </tr>
                    </thead>

                    <tbody>
                      {ev.confusion_pairs.map((c, idx) => (
                        <tr key={idx}>
                          <td className="mono" style={{ fontWeight: 700 }}>
                            {c.actual}
                          </td>
                          <td
                            className="mono"
                            style={{
                              color: "var(--amber)",
                              fontWeight: 700,
                            }}
                          >
                            {c.predicted}
                          </td>
                          <td>{c.count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>
              Per-Class Accuracy, Precision, Recall &amp; F1-Score
            </div>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Sign</th>
                    <th>Samples</th>
                    <th>Correct</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                  </tr>
                </thead>

                <tbody>
                  {(ev.per_class || []).map((c) => (
                    <tr key={c.label}>
                      <td className="mono" style={{ fontWeight: 800 }}>
                        {c.label}
                      </td>
                      <td>{c.samples}</td>
                      <td>{c.correct}</td>
                      <td>
                        <span
                          className={`badge ${
                            c.accuracy === 100
                              ? "badge-green"
                              : "badge-amber"
                          }`}
                        >
                          {c.accuracy}%
                        </span>
                      </td>
                      <td>{c.precision}%</td>
                      <td>{c.recall}%</td>
                      <td>{c.f1_score}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === "training" && (
        <AdminDatasetTrainer
          vocabulary={vocabulary}
          onTrained={() => {
            loadAll();
            onRefreshShared?.();
          }}
          onError={(msg) => setError(msg)}
          onNotice={(msg) => flash(msg)}
        />
      )}

      {tab === "feedback" && (
        <div className="card">
          <div className="card-title" style={{ marginBottom: 12 }}>
            User Prediction Feedback &amp; Correction Queue
          </div>

          {feedback.length === 0 ? (
            <p style={{ fontSize: 13, color: "var(--slate-500)" }}>
              No feedback submitted yet.
            </p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Predicted</th>
                    <th>Corrected</th>
                    <th>Confidence</th>
                    <th>Context</th>
                    <th>Notes</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>

                <tbody>
                  {feedback.map((f) => (
                    <tr key={f.id}>
                      <td
                        className="mono"
                        style={{ fontWeight: 700, color: "var(--rose)" }}
                      >
                        {f.predicted_label}
                      </td>
                      <td
                        className="mono"
                        style={{
                          fontWeight: 700,
                          color: "var(--emerald)",
                        }}
                      >
                        {f.corrected_label}
                      </td>
                      <td>{f.confidence}%</td>
                      <td>{f.sentence_context || "-"}</td>
                      <td style={{ maxWidth: 220 }}>
                        {f.notes || "-"}
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            f.status === "approved"
                              ? "badge-green"
                              : f.status === "rejected"
                              ? "badge-rose"
                              : "badge-amber"
                          }`}
                        >
                          {f.status}
                        </span>
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            className="btn btn-success btn-sm"
                            onClick={() =>
                              reviewFeedback(f.id, "approved")
                            }
                            title="Approve for retraining"
                          >
                            <Check size={13} />
                          </button>

                          <button
                            className="btn btn-danger btn-sm"
                            onClick={() =>
                              reviewFeedback(f.id, "rejected")
                            }
                            title="Reject"
                          >
                            <X size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === "vocabulary" && (
        <div style={{ display: "grid", gap: 16 }}>
          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>
              Add Sign to Vocabulary
            </div>

            <form
              onSubmit={addVocab}
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 130px 140px 2fr auto",
                gap: 10,
                alignItems: "end",
              }}
            >
              <div>
                <label className="form-label">Sign Label</label>
                <input
                  className="input"
                  required
                  placeholder="e.g. WELCOME"
                  value={newSign.label}
                  onChange={(e) =>
                    setNewSign({
                      ...newSign,
                      label: e.target.value,
                    })
                  }
                />
              </div>

              <div>
                <label className="form-label">Category</label>
                <select
                  className="select"
                  value={newSign.category}
                  onChange={(e) =>
                    setNewSign({
                      ...newSign,
                      category: e.target.value,
                    })
                  }
                >
                  <option value="alphabet">Alphabet</option>
                  <option value="word">Word</option>
                  <option value="phrase">Phrase</option>
                </select>
              </div>

              <div>
                <label className="form-label">Hand Type</label>
                <select
                  className="select"
                  value={newSign.hand_type}
                  onChange={(e) =>
                    setNewSign({
                      ...newSign,
                      hand_type: e.target.value,
                    })
                  }
                >
                  <option value="one-handed">One-Handed</option>
                  <option value="two-handed">Two-Handed</option>
                </select>
              </div>

              <div>
                <label className="form-label">Description</label>
                <input
                  className="input"
                  placeholder="Gesture posture description"
                  value={newSign.description}
                  onChange={(e) =>
                    setNewSign({
                      ...newSign,
                      description: e.target.value,
                    })
                  }
                />
              </div>

              <button className="btn btn-primary" type="submit">
                <Plus size={15} /> Add
              </button>
            </form>
          </div>

          <div className="card">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Label</th>
                    <th>Category</th>
                    <th>Hand Type</th>
                    <th>Samples</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>

                <tbody>
                  {vocabulary.map((v) => (
                    <tr key={v.id}>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {v.label}
                      </td>
                      <td>{v.category}</td>
                      <td>{v.hand_type}</td>
                      <td>{v.sample_count}</td>
                      <td>
                        <span
                          className={`badge ${
                            v.is_active ? "badge-green" : "badge-slate"
                          }`}
                        >
                          {v.is_active ? "Active" : "Disabled"}
                        </span>
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            className="btn btn-outline btn-sm"
                            onClick={() => toggleVocab(v)}
                          >
                            {v.is_active ? "Disable" : "Enable"}
                          </button>

                          <button
                            className="btn btn-danger btn-sm"
                            onClick={() => deleteVocab(v.id)}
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
      )}

      {tab === "languages" && (
        <div style={{ display: "grid", gap: 16 }}>
          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>
              Add Output Language
            </div>

            <form
              onSubmit={addLanguage}
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 90px 1fr 120px auto",
                gap: 10,
                alignItems: "end",
              }}
            >
              <div>
                <label className="form-label">Language Name</label>
                <input
                  className="input"
                  required
                  placeholder="e.g. Malayalam"
                  value={newLang.name}
                  onChange={(e) =>
                    setNewLang({
                      ...newLang,
                      name: e.target.value,
                    })
                  }
                />
              </div>

              <div>
                <label className="form-label">Code</label>
                <input
                  className="input"
                  required
                  placeholder="ml"
                  value={newLang.code}
                  onChange={(e) =>
                    setNewLang({
                      ...newLang,
                      code: e.target.value,
                    })
                  }
                />
              </div>

              <div>
                <label className="form-label">Native Script</label>
                <input
                  className="input"
                  required
                  placeholder="മലയാളം"
                  value={newLang.native_name}
                  onChange={(e) =>
                    setNewLang({
                      ...newLang,
                      native_name: e.target.value,
                    })
                  }
                />
              </div>

              <div>
                <label className="form-label">TTS Locale</label>
                <input
                  className="input"
                  required
                  value={newLang.speech_locale}
                  onChange={(e) =>
                    setNewLang({
                      ...newLang,
                      speech_locale: e.target.value,
                    })
                  }
                />
              </div>

              <button className="btn btn-primary" type="submit">
                <Plus size={15} /> Add
              </button>
            </form>
          </div>

          <div className="card">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Native</th>
                    <th>ISO Code</th>
                    <th>Speech Locale</th>
                    <th>Status</th>
                    <th>Toggle</th>
                  </tr>
                </thead>

                <tbody>
                  {languages.map((l) => (
                    <tr key={l.id}>
                      <td style={{ fontWeight: 700 }}>{l.name}</td>
                      <td>{l.native_name}</td>
                      <td className="mono">{l.code}</td>
                      <td className="mono">{l.speech_locale}</td>
                      <td>
                        <span
                          className={`badge ${
                            l.is_active ? "badge-green" : "badge-slate"
                          }`}
                        >
                          {l.is_active ? "Active" : "Disabled"}
                        </span>
                      </td>
                      <td>
                        <button
                          className="btn btn-outline btn-sm"
                          onClick={() => toggleLanguage(l)}
                        >
                          {l.is_active ? "Disable" : "Enable"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === "users" && (
        <div className="card">
          <div className="card-title" style={{ marginBottom: 12 }}>
            Registered Users &amp; Role Access
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Username</th>
                  <th>Name</th>
                  <th>Role</th>
                  <th>Preferred Language</th>
                  <th>Status</th>
                  <th>Joined</th>
                </tr>
              </thead>

              <tbody>
                {users.map((u) => (
                  <tr key={u.id}>
                    <td style={{ fontWeight: 700 }}>{u.username}</td>
                    <td>{u.full_name}</td>
                    <td>
                      {u.username === "Signer" ? (
                        <span className="badge badge-blue">
                          Admin (Primary)
                        </span>
                      ) : (
                        <select
                          className="select"
                          style={{
                            width: 120,
                            padding: "4px 8px",
                            fontSize: 12,
                          }}
                          value={u.role}
                          onChange={(e) =>
                            updateUser(u, {
                              role: e.target.value,
                            })
                          }
                        >
                          <option value="signer">Signer</option>
                          <option value="listener">Listener</option>
                        </select>
                      )}
                    </td>

                    <td>{u.preferred_language}</td>

                    <td>
                      {u.username === "Signer" ? (
                        <span className="badge badge-green">Active</span>
                      ) : (
                        <button
                          className={`btn btn-sm ${
                            u.is_active ? "btn-outline" : "btn-danger"
                          }`}
                          onClick={() =>
                            updateUser(u, {
                              is_active: !u.is_active,
                            })
                          }
                        >
                          {u.is_active ? "Active" : "Suspended"}
                        </button>
                      )}
                    </td>

                    <td
                      style={{
                        fontSize: 12,
                        color: "var(--slate-500)",
                      }}
                    >
                      {new Date(u.date_joined).toLocaleDateString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
