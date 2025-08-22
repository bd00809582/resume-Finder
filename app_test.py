import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS


# Initialize Flask app
app = Flask(__name__)
CORS(app)  # enable CORS for frontend requests


@app.route('/')
def home():
    return render_template('matcher.html')


# --- Run server ---
if __name__ == '__main__':
    app.run(debug=True)
