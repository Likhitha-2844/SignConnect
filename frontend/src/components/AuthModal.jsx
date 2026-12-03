import React, { useState } from "react";
import { X, ShieldCheck, UserPlus, LogIn } from "lucide-react";
import { apiFetch, setStoredAuth } from "../api";

export default function AuthModal({ languages, onClose, onAuthSuccess }) {
  const [mode, setMode] = useState("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState("signer");
  const [preferredLanguage, setPreferredLanguage] = useState("Hindi");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function submitForm(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const endpoint = mode === "login" ? "/api/auth/login/" : "/api/auth/register/";
      const payload =
        mode === "login"
          ? { username, password }
          : {
              username,
              password,
              email,
              full_name: fullName,
              role,
              preferred_language: preferredLanguage,
            };
      const data = await apiFetch(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setStoredAuth(data);
      onAuthSuccess(data.user);
    } catch (err) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div className="card-header" style={{ marginBottom: 12 }}>
          <div className="card-title">
            {mode === "login" ? <LogIn size={18} /> : <UserPlus size={18} />}
            {mode === "login" ? "Sign In to SignSpeak ISL" : "Create Account"}
          </div>
          <button className="btn btn-outline btn-sm" onClick={onClose} aria-label="Close">
            <X size={15} />
          </button>
        </div>

        <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
          <button
            type="button"
            className={`btn btn-sm ${mode === "login" ? "btn-primary" : "btn-outline"}`}
            style={{ flex: 1 }}
            onClick={() => {
              setMode("login");
              setError("");
            }}
          >
            Login
          </button>
          <button
            type="button"
            className={`btn btn-sm ${mode === "register" ? "btn-primary" : "btn-outline"}`}
            style={{ flex: 1 }}
            onClick={() => {
              setMode("register");
              setError("");
            }}
          >
            Register
          </button>
        </div>

        {error && (
          <div className="alert-banner err" style={{ marginBottom: 12 }}>
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={submitForm} style={{ display: "grid", gap: 11 }}>
          <div>
            <label className="form-label">Username</label>
            <input
              className="input"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="Enter username"
            />
          </div>

          {mode === "register" && (
            <>
              <div>
                <label className="form-label">Full Name</label>
                <input
                  className="input"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Your name"
                />
              </div>
              <div>
                <label className="form-label">Email</label>
                <input
                  className="input"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@example.com"
                />
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="form-label">User Role</label>
                  <select className="select" value={role} onChange={(e) => setRole(e.target.value)}>
                    <option value="signer">Signer (User)</option>
                    <option value="listener">Listener</option>
                  </select>
                </div>
                <div>
                  <label className="form-label">Preferred Language</label>
                  <select
                    className="select"
                    value={preferredLanguage}
                    onChange={(e) => setPreferredLanguage(e.target.value)}
                  >
                    {(languages.length ? languages : [{ name: "English" }, { name: "Hindi" }, { name: "Kannada" }]).map(
                      (l) => (
                        <option key={l.name} value={l.name}>
                          {l.name}
                        </option>
                      )
                    )}
                  </select>
                </div>
              </div>
            </>
          )}

          <div>
            <label className="form-label">Password</label>
            <input
              className="input"
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
            />
          </div>

          <button className="btn btn-primary" type="submit" disabled={loading}>
            {loading ? "Please wait..." : mode === "login" ? "Sign In" : "Create Account"}
          </button>
        </form>

        <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--border)", fontSize: 12, color: "var(--slate-500)", display: "flex", alignItems: "center", gap: 6 }}>
          <ShieldCheck size={14} /> Administrator access is restricted to the authorized Admin account.
        </div>
      </div>
    </div>
  );
}
