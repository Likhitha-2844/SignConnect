const TOKEN_KEY = "isl_access_token";
const REFRESH_KEY = "isl_refresh_token";
const USER_KEY = "isl_user";

export function getStoredAuth() {
  try {
    const token = localStorage.getItem(TOKEN_KEY);
    const refresh = localStorage.getItem(REFRESH_KEY);
    const userRaw = localStorage.getItem(USER_KEY);
    return {
      token,
      refresh,
      user: userRaw ? JSON.parse(userRaw) : null,
    };
  } catch {
    return { token: null, refresh: null, user: null };
  }
}

export function setStoredAuth({ access, refresh, user }) {
  if (access) localStorage.setItem(TOKEN_KEY, access);
  if (refresh) localStorage.setItem(REFRESH_KEY, refresh);
  if (user) localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearStoredAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(REFRESH_KEY);
  localStorage.removeItem(USER_KEY);
}

export async function apiFetch(path, options = {}) {
  const { token } = getStoredAuth();
  const headers = {
    ...(options.body && !(options.body instanceof FormData)
      ? { "Content-Type": "application/json" }
      : {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.headers || {}),
  };

  const res = await fetch(path, {
    ...options,
    headers,
  });

  if (res.status === 204) return null;

  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await res.json()
    : await res.text();

  if (!res.ok) {
    const msg =
      typeof data === "object" && data !== null
        ? data.detail || data.error || JSON.stringify(data)
        : String(data || `Request failed (${res.status})`);
    throw new Error(msg);
  }
  return data;
}

export const SPEECH_LOCALES = {
  English: "en-IN",
  Hindi: "hi-IN",
  Kannada: "kn-IN",
  Tamil: "ta-IN",
  Telugu: "te-IN",
};

export function playBrowserSpeech(text, language) {
  if (!("speechSynthesis" in window)) return false;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = SPEECH_LOCALES[language] || "en-IN";
  utter.rate = 0.95;
  window.speechSynthesis.speak(utter);
  return true;
}

export async function speakMultilingual(text, language) {
  const clean = (text || "").trim();
  if (!clean) throw new Error("No text to speak.");

  const url = `/api/speak/?text=${encodeURIComponent(clean)}&lang=${encodeURIComponent(language)}`;
  try {
    const audio = new Audio(url);
    await audio.play();
    return "server-gtts";
  } catch {
    const ok = playBrowserSpeech(clean, language);
    if (!ok) throw new Error("Speech synthesis unavailable in this browser.");
    return "browser-webspeech";
  }
}
