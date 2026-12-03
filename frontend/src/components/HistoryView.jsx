import React, { useEffect, useState } from "react";
import { History, Search, Trash2, Volume2, RefreshCw } from "lucide-react";
import { apiFetch, speakMultilingual } from "../api";

export default function HistoryView({ currentUser, languages }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [langFilter, setLangFilter] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    fetchHistory();
  }, [currentUser, langFilter]);

  async function fetchHistory() {
    setLoading(true);
    setError("");
    try {
      const qs = langFilter ? `?language=${encodeURIComponent(langFilter)}` : "";
      const data = await apiFetch(`/api/conversations/${qs}`);
      setItems(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleDelete(id) {
    try {
      await apiFetch(`/api/conversations/${id}/`, { method: "DELETE" });
      setItems((prev) => prev.filter((item) => item.id !== id));
    } catch (err) {
      setError(err.message);
    }
  }

  const filtered = items.filter((item) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      item.recognized_text.toLowerCase().includes(q) ||
      (item.translated_text || "").toLowerCase().includes(q)
    );
  });

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <History size={18} color="#1d4ed8" /> Conversation History
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <div style={{ position: "relative" }}>
            <input
              className="input"
              style={{ width: 220, paddingLeft: 30 }}
              placeholder="Search phrases..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <Search size={14} style={{ position: "absolute", left: 10, top: 12, color: "#64748b" }} />
          </div>
          <select
            className="select"
            style={{ width: 150 }}
            value={langFilter}
            onChange={(e) => setLangFilter(e.target.value)}
          >
            <option value="">All Languages</option>
            {(languages.length ? languages : [{ name: "English" }, { name: "Hindi" }, { name: "Kannada" }]).map(
              (l) => (
                <option key={l.name} value={l.name}>
                  {l.name}
                </option>
              )
            )}
          </select>
          <button className="btn btn-outline btn-sm" onClick={fetchHistory}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="alert-banner err" style={{ marginBottom: 12 }}>
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <p style={{ fontSize: 14, color: "var(--slate-500)" }}>Loading conversation history...</p>
      ) : filtered.length === 0 ? (
        <p style={{ fontSize: 14, color: "var(--slate-500)" }}>
          No conversations found. Sign a word or sentence in Signer Studio and click &ldquo;Save to History&rdquo;.
        </p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Recognized Text</th>
                <th>Translation</th>
                <th>Language</th>
                <th>Confidence</th>
                <th>User</th>
                <th>Date</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((item) => (
                <tr key={item.id}>
                  <td className="mono" style={{ fontWeight: 700 }}>{item.recognized_text}</td>
                  <td style={{ fontWeight: 600, color: "var(--primary)" }}>{item.translated_text}</td>
                  <td><span className="badge badge-blue">{item.target_language}</span></td>
                  <td>{item.avg_confidence ? `${item.avg_confidence}%` : "-"}</td>
                  <td>{item.username}</td>
                  <td style={{ fontSize: 12, color: "var(--slate-500)" }}>
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn btn-success btn-sm"
                        onClick={() =>
                          speakMultilingual(item.translated_text || item.recognized_text, item.target_language)
                        }
                      >
                        <Volume2 size={13} /> Speak
                      </button>
                      {currentUser && (
                        <button className="btn btn-danger btn-sm" onClick={() => handleDelete(item.id)}>
                          <Trash2 size={13} />
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
