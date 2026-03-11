from flask import Flask, jsonify, render_template, request

from src.chatbot import SmartCampusChatbot

app = Flask(__name__)
chatbot = SmartCampusChatbot(
    intents_path="data/intents_dataset.json",
    knowledge_path="data/knowledge_base.json",
)


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/chat")
def chat():
    payload = request.get_json(force=True)
    message = payload.get("message", "")
    if not message.strip():
        return jsonify({"error": "Message tidak boleh kosong."}), 400

    response = chatbot.generate_response(message)
    return jsonify({"response": response})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
