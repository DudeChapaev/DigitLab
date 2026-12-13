from app import app, folder
import json
client = app.test_client()
assert client.get('/').status_code == 200
for x in [[], [[0]*28]*28, [[256]*28]*28, [[True]*28]*28]:
    assert client.post('/predict',json={'pixels':x}).status_code == 400
sample=json.loads((folder/'sample.json').read_text())
expected=json.loads((folder/'metrics.json').read_text())
r=client.post('/predict',json=sample)
assert r.status_code==200
a=r.get_json()
assert len(a['scores'])==10 and abs(sum(a['scores'])-1)<1e-5
assert a['digit']==expected['sample_digit']
assert abs(a['score']-expected['sample_score'])<1e-4
print('OK',a)
