# Crema EI System — Backend

Flask/Python backend for the **Crema** app, powered by [Groq](https://groq.com). Handles AI-driven emotional intelligence coaching conversations and scenario feedback.

## Overview

Crema is an emotional intelligence (EI) coaching app that helps users practice and improve their interpersonal and self-awareness skills through realistic, guided conversations. This backend service powers the AI coaching engine: it manages session state, generates context-aware conversational responses via Groq's LLM API, and evaluates completed sessions to produce structured EI feedback and scoring.

A typical session flow looks like this:

1. The client calls `/start` to initialize a new coaching scenario and receive an opening prompt.
2. The user and AI coach exchange messages through `/reply`, with the backend maintaining conversation context and steering the dialogue toward the scenario's learning goals.
3. Once the conversation concludes, `/end` analyzes the full exchange and returns feedback — highlighting strengths, growth areas, and an EI score — to help the user reflect on their performance.

This backend is designed to be lightweight and deployment-friendly on Render, with the Flutter frontend consuming these endpoints to drive the in-app coaching experience.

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
