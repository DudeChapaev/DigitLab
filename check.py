import json
from app import app, folder

client = app.test_client()
page = client.get('/')
assert page.status_code == 200 and b'id="pad"' in page.data
assert client.get('/predict').status_code == 405
assert client.post('/predict', data='invalid').status_code == 400
assert client.post('/predict', data='x' * 33000, content_type='application/json').status_code == 413

for pixels in [[], [[0]*28]*28, [[256]*28]*28, [[True]*28]*28, [[-1]*28]*28]:
    response = client.post('/predict', json={'pixels': pixels})
    assert response.status_code == 400 and 'error' in response.get_json()

sample = json.loads((folder/'sample.json').read_text(encoding='utf-8'))
expected = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
response = client.post('/predict', json=sample)
assert response.status_code == 200
result = response.get_json()
scores = result['scores']
assert len(scores) == 10 and abs(sum(scores) - 1) < 1e-5
assert all(0 <= score <= 1 for score in scores)
assert result['digit'] == scores.index(max(scores)) == expected['sample_digit']
assert abs(result['score'] - expected['sample_score']) < 1e-4
print('OK', result['digit'], result['score'])
