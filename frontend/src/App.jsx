import React, { useEffect, useState } from "react";
import {
  BookOpen,
  Camera,
  Hand,
  Headphones,
  History,
  LogIn,
  LogOut,
  ShieldCheck,
} from "lucide-react";
import { apiFetch, clearStoredAuth, getStoredAuth } from "./api";
import AuthModal from "./components/AuthModal";
import SignerStudio from "./components/SignerStudio";
import ListenerView from "./components/ListenerView";
import HistoryView from "./components/HistoryView";
import VocabularyView from "./components/VocabularyView";
import AdminDashboard from "./components/AdminDashboard";

export default function App() {
  const [user, setUser] = useState(() => getStoredAuth().user);
  const [activeTab, setActiveTab] = useState(() => {
    const role = getStoredAuth().user?.role;
    if (role === "admin") return "admin";
    if (role === "listener") return "listener";
    return "signer";
  });
  const [languages, setLanguages] = useState([]);
  const [targetLanguage, setTargetLanguage] = useState(
    () => getStoredAuth().user?.preferred_language || "Hindi"
  );
  const [sharedSentence, setSharedSentence] = useState("");
  const [sharedTranslation, setSharedTranslation] = useState("");
  const [authModalOpen, setAuthModalOpen] = useState(false);

  useEffect(() => {
    loadLanguages();
    const { token } = getStoredAuth();
    if (token) {
      apiFetch("/api/auth/me/")
        .then((u) => {
          setUser(u);
          if (u.preferred_language) setTargetLanguage(u.preferred_language);
        })
        .catch(() => {
          clearStoredAuth();
          setUser(null);
        });
    }
  }, []);

  function loadLanguages() {
    apiFetch("/api/languages/")
      .then((data) => {
        if (Array.isArray(data)) setLanguages(data);
      })
      .catch(() => {});
  }

  function handleAuthSuccess(loggedInUser) {
    setUser(loggedInUser);
    setAuthModalOpen(false);
    if (loggedInUser.preferred_language) {
      setTargetLanguage(loggedInUser.preferred_language);
    }
    if (loggedInUser.role === "admin") setActiveTab("admin");
    else if (loggedInUser.role === "listener") setActiveTab("listener");
    else setActiveTab("signer");
  }

  function handleLogout() {
    clearStoredAuth();
    setUser(null);
    if (activeTab === "admin") setActiveTab("signer");
  }

  const isAdmin = user?.role === "admin";

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon">
              <Hand size={20} />
            </div>
            <div>
              <div className="brand-title">SignSpeak ISL</div>
              <div className="brand-sub">Multilingual Sign Language Recognition &amp; Speech System</div>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Main Navigation">
            <button
              className={`nav-tab ${activeTab === "signer" ? "active" : ""}`}
              onClick={() => setActiveTab("signer")}
            >
              <Camera size={15} /> Signer Studio
            </button>
            <button
              className={`nav-tab ${activeTab === "listener" ? "active" : ""}`}
              onClick={() => setActiveTab("listener")}
            >
              <Headphones size={15} /> Listener View
            </button>
            <button
              className={`nav-tab ${activeTab === "history" ? "active" : ""}`}
              onClick={() => setActiveTab("history")}
            >
              <History size={15} /> History
            </button>
            <button
              className={`nav-tab ${activeTab === "vocabulary" ? "active" : ""}`}
              onClick={() => setActiveTab("vocabulary")}
            >
              <BookOpen size={15} /> Vocabulary
            </button>
            {isAdmin && (
              <button
                className={`nav-tab ${activeTab === "admin" ? "active" : ""}`}
                onClick={() => setActiveTab("admin")}
              >
                <ShieldCheck size={15} /> Admin Dashboard
              </button>
            )}
          </nav>

          <div className="user-pill">
            {user ? (
              <>
                <span className={`role-chip ${user.role}`}>{user.role}</span>
                <span style={{ fontSize: 13, fontWeight: 600 }}>{user.username}</span>
                <button className="btn btn-ghost-light btn-sm" onClick={handleLogout}>
                  <LogOut size={14} /> Logout
                </button>
              </>
            ) : (
              <button className="btn btn-primary btn-sm" onClick={() => setAuthModalOpen(true)}>
                <LogIn size={14} /> Sign In
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="page-wrap">
        {activeTab === "signer" && (
          <SignerStudio
            languages={languages}
            targetLanguage={targetLanguage}
            onChangeLanguage={setTargetLanguage}
            sharedSentence={sharedSentence}
            sharedTranslation={sharedTranslation}
            onUpdateConversationOutput={(s, t) => {
              setSharedSentence(s);
              setSharedTranslation(t);
            }}
          />
        )}

        {activeTab === "listener" && (
          <ListenerView
            languages={languages}
            targetLanguage={targetLanguage}
            onChangeLanguage={setTargetLanguage}
            sharedSentence={sharedSentence}
            sharedTranslation={sharedTranslation}
          />
        )}

        {activeTab === "history" && <HistoryView currentUser={user} languages={languages} />}

        {activeTab === "vocabulary" && <VocabularyView />}

        {activeTab === "admin" && isAdmin && <AdminDashboard onRefreshShared={loadLanguages} />}
      </main>

      {authModalOpen && (
        <AuthModal
          languages={languages}
          onClose={() => setAuthModalOpen(false)}
          onAuthSuccess={handleAuthSuccess}
        />
      )}
    </div>
  );
}
