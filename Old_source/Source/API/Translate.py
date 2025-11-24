from flask import Flask, request, jsonify
from deep_translator import GoogleTranslator

app = Flask(__name__)
@app.route('/translate', methods=['GET'])
def translate():
    print("Translating...")
    text = request.args.get('text')
    translated = GoogleTranslator(source='vi', target='en').translate(text)
    response = jsonify(translated)
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Credentials', 'true')
    response.success = True
    return response