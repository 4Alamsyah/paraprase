# Gemini Paraphrase App

Aplikasi web untuk memparafrase teks agar terdengar seperti ditulis manusia, mendeteksi teks AI, dan menghumanisasi teks menggunakan Google Gemini API.

## Fitur

| Endpoint | Deskripsi |
|---|---|
| `POST /api/paraphrase` | Parafrase teks dengan tone tertentu |
| `POST /api/detect-ai` | Deteksi apakah teks ditulis AI atau manusia |
| `POST /api/humanize` | Humanisasi teks dengan optimization loop statistik |

### Tone yang Didukung
- `formal` — Profesional tapi tetap natural
- `santai` — Kasual, seperti nulis blog atau chat
- `akademik` — Gaya jurnal/paper tapi mudah dibaca
- `bisnis` — Jelas, to the point, professional

### Cara Kerja Humanize
1. **Candidate Generation** — Gemini menghasilkan N variasi parafrase (temperature tinggi)
2. **Statistical Scoring** — Setiap kandidat dinilai berdasarkan:
   - *Burstiness*: Variasi panjang kalimat (standar deviasi)
   - *Shannon Entropy*: Keragaman kosakata
3. **Selection** — Kandidat dengan skor tertinggi dipilih sebagai output final

## Prasyarat

- Python 3.10+
- Google Gemini API Key ([dapatkan di sini](https://aistudio.google.com/app/apikey))

## Instalasi

```bash
# 1. Clone repo
git clone <repo-url>
cd paraprase

# 2. Install dependencies
pip install fastapi uvicorn google-genai python-dotenv numpy nltk

# 3. Buat file .env
cp .env.example .env
# lalu isi GEMINI_API_KEY=your_api_key_here
```

## Konfigurasi

Buat file `.env` di root project:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## Menjalankan

```bash
uvicorn main:app --reload
```

Buka browser ke `http://localhost:8000`

## Struktur Project

```
paraprase/
├── main.py              # FastAPI app & endpoint definitions
├── humanizer_gemini.py  # Optimization loop (candidate gen + scoring)
├── index.html           # Frontend UI
├── .env                 # API key (tidak di-commit)
└── .gitignore
```

## API Usage

### Paraphrase
```bash
curl -X POST http://localhost:8000/api/paraphrase \
  -H "Content-Type: application/json" \
  -d '{"text": "Teks yang ingin diparafrase.", "tone": "santai"}'
```

### Detect AI
```bash
curl -X POST http://localhost:8000/api/detect-ai \
  -H "Content-Type: application/json" \
  -d '{"text": "Teks yang ingin dideteksi."}'
```

### Humanize
```bash
curl -X POST http://localhost:8000/api/humanize \
  -H "Content-Type: application/json" \
  -d '{"text": "Teks AI yang ingin dihumanisasi.", "tone": "formal", "candidates": 3}'
```

## Tech Stack

- **Backend**: FastAPI + Python
- **AI Model**: Google Gemini 2.5 Flash
- **Scoring**: NumPy + NLTK
- **Frontend**: HTML/CSS/JS (vanilla)
