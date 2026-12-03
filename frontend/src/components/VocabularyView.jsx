import React, { useEffect, useState } from "react";
import { BookOpen, Search } from "lucide-react";
import { apiFetch } from "../api";

export default function VocabularyView() {
  const [items, setItems] = useState([]);
  const [category, setCategory] = useState("");
  const [handType, setHandType] = useState("");
  const [search, setSearch] = useState("");

  useEffect(() => {
    apiFetch("/api/vocabulary/")
      .then((data) => setItems(Array.isArray(data) ? data : []))
      .catch(() => setItems([]));
  }, []);

  const filtered = items.filter((v) => {
    if (category && v.category !== category) return false;
    if (handType && v.hand_type !== handType) return false;
    if (search.trim()) {
      const q = search.toLowerCase();
      return (
        v.label.toLowerCase().includes(q) ||
        (v.description || "").toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <BookOpen size={18} color="#1d4ed8" /> ISL Sign Vocabulary ({filtered.length} signs)
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <div style={{ position: "relative" }}>
            <input
              className="input"
              style={{ width: 200, paddingLeft: 30 }}
              placeholder="Search sign..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <Search size={14} style={{ position: "absolute", left: 10, top: 12, color: "#64748b" }} />
          </div>
          <select className="select" style={{ width: 140 }} value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">All Categories</option>
            <option value="alphabet">Alphabet (A–Z)</option>
            <option value="word">Words</option>
            <option value="phrase">Phrases</option>
          </select>
          <select className="select" style={{ width: 150 }} value={handType} onChange={(e) => setHandType(e.target.value)}>
            <option value="">All Hand Types</option>
            <option value="one-handed">One-Handed</option>
            <option value="two-handed">Two-Handed</option>
            <option value="dynamic">Dynamic Motion</option>
          </select>
        </div>
      </div>

      <div className="vocab-grid">
        {filtered.map((item) => (
          <div className="vocab-card" key={item.id}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="mono" style={{ fontSize: 20, fontWeight: 800, color: "var(--primary)" }}>
                {item.label}
              </span>
              <span
                className={`badge ${
                  item.hand_type === "dynamic"
                    ? "badge-amber"
                    : item.hand_type === "one-handed"
                    ? "badge-green"
                    : "badge-blue"
                }`}
              >
                {item.hand_type}
              </span>
            </div>
            <div style={{ fontSize: 12, color: "var(--slate-600)", lineHeight: 1.45 }}>
              {item.description || "Indian Sign Language sign"}
            </div>
            <div style={{ marginTop: "auto", paddingTop: 6, fontSize: 11, color: "var(--slate-500)" }}>
              Category: <strong>{item.category}</strong> &bull; Samples: {item.sample_count}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
