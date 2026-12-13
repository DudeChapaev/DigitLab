import base64
import hashlib
import json
from pathlib import Path
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow import keras

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32768
folder = Path(__file__).parent / 'model'
model = keras.models.model_from_json((folder/'model.json').read_text(encoding='utf-8'))
# При переобучении используем стандартный экспорт Keras из train.ipynb.
h5 = folder / 'model.weights.h5'
if h5.exists():
    model.load_weights(str(h5))
else:
    # В релизе браузер и сервер читают одни и те же четыре массива float32.
    text = (folder / 'weights.js').read_text(encoding='utf-8')
    encoded = text.split(chr(96))[1]
    raw = base64.b64decode(''.join(encoded.split()), validate=True)
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    if hashlib.sha256(raw).hexdigest() != metrics['sha256']:
        raise ValueError('Контрольная сумма весов не совпадает')
    values = np.frombuffer(raw, dtype='<f4')
    arrays = []
    start = 0
    for param in model.get_weights():
        end = start + param.size
        arrays.append(values[start:end].reshape(param.shape))
        start = end
    if start != values.size:
        raise ValueError('Размер весов не совпадает с архитектурой')
    model.set_weights(arrays)


@app.get('/')
def home():
    return render_template('index.html')

@app.errorhandler(413)
def large(_):
    return jsonify(error='Слишком большой запрос'), 413

@app.post('/predict')
def predict():
    body = request.get_json(silent=True)
    rows = body.get('pixels') if isinstance(body, dict) else None
    if not isinstance(rows, list) or len(rows) != 28 or any(
        not isinstance(row, list) or len(row) != 28 or
        any(type(v) is not int or not 0 <= v <= 255 for v in row)
        for row in rows):
        return jsonify(error='Нужна матрица 28 × 28 целых чисел от 0 до 255'), 400
    x = np.array(rows, dtype='float32')
    if x.max() == 0:
        return jsonify(error='Нарисуйте цифру'), 400
    scores = model.predict(x[None, ...], verbose=0)[0]
    return jsonify(digit=int(scores.argmax()), score=float(scores.max()),
                   scores=scores.tolist())

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
