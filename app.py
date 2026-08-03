import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests

app = Flask(__name__)
CORS(app)  # allow your frontend (any domain) to call this backend

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@app.route("/")
def health():
    return "CV Builder AI backend is running (Groq)."


@app.route("/api/generate", methods=["POST"])
def generate():
    if not GROQ_API_KEY:
        return jsonify({"error": "Server is missing GROQ_API_KEY env variable"}), 500

    data = request.get_json(force=True, silent=True) or {}
    system = data.get("system", "")
    prompt = data.get("prompt", "")

    if not prompt:
        return jsonify({"error": "Missing 'prompt'"}), 400

    try:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "max_tokens": 1200,
            },
            timeout=45,
        )
        result = resp.json()

        if "error" in result:
            return jsonify({"error": result["error"].get("message", "Groq API error")}), 500

        text = result["choices"][0]["message"]["content"]
        return jsonify({"text": text.strip()})

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Could not reach Groq API: {e}"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
