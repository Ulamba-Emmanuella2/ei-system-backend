# Crema EI System — Backend

Flask/Python backend for the **Crema** app, powered by [Groq](https://groq.com). Handles AI-driven emotional intelligence coaching conversations and scenario feedback.

## Related Repositories

- **Backend** — this repo
- **Frontend (Flutter)** — [crema__](https://github.com/krisstrange/crema__)

## Tech Stack

- Python / Flask
- Groq API
- Hosted on [Render](https://render.com)

## API Endpoints

| Endpoint | Description |
|---|---|
| `/start` | Initializes a coaching session |
| `/reply` | Handles conversational exchanges |
| `/end` | Finalizes the session and returns EI feedback/scoring |

## Setup

1. Clone this repo
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set required environment variables (e.g. Groq API key)
4. Run the server:
   ```bash
   python app.py
   ```

## License

TBD
