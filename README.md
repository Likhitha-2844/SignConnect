# Multilingual Sign Language Recognition & Speech Conversion System

Full-stack assistive web application built with **React.js + Vite**, **MediaPipe HandLandmarker (in-browser)**, **Django REST Framework + JWT**, and **MySQL**.

## Features Implemented
- **Privacy-by-Design Browser Landmarks**: MediaPipe extracts 21-point 3D hand landmarks directly in the browser; raw webcam video never leaves the device.
- **Role-Based Access (JWT)**:
  - **Signer**: Live webcam recognition, 30-frame sequence buffer, 1.2s gesture-hold auto-commit, low-confidence confirmation prompts, sentence builder, multilingual translation, speech synthesis, and prediction correction feedback.
  - **Listener**: High-contrast output screen with language switcher (`English`, `Hindi`, `Kannada`, `Tamil`, `Telugu`), auto-speak toggle, and conversation feed.
  - **Admin Dashboard**: Accuracy & usage reports (overall accuracy, macro F1, per-class precision/recall/F1, confusion pairs), downloadable CSV & JSON reports, feedback review queue, sign vocabulary CRUD (50 seeded ISL signs), language manager, and user role management.
- **History & Feedback Loop**: Persistent conversation history and user correction submissions stored in MySQL (or SQLite fallback with `USE_SQLITE=1`).

## Setup & Run

### 1. MySQL Database Setup
```sql
mysql -u root -p < database_setup.sql
```
Copy `.env.example` to `.env` and set `DB_PASSWORD` if your local MySQL root account uses a password. (To run immediately without MySQL, set `USE_SQLITE=1`.)

### 2. Backend Setup & Seed
```powershell
python manage.py migrate
python manage.py seed_isl_data
python manage.py runserver 127.0.0.1:8000
```

### 3. Frontend Build / Dev
```powershell
cd frontend
npm install
npm run build
```
Once built, Django serves the full React website at `http://127.0.0.1:8000/`. For Vite hot-reload development, run `npm run dev` in `frontend/` (`http://localhost:5173/`).

### Demo Accounts
| Role | Username | Password |
| :--- | :--- | :--- |
| Signer | `signer` | `Signer@123` |
| Listener | `listener` | `Listener@123` |
| Admin | `admin` | `Admin@123` |
