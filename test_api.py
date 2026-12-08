import json
from pathlib import Path
from urllib.request import Request, urlopen
payload=json.loads(Path("sample_request.json").read_text())
req=Request("http://127.0.0.1:5000/predict",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
print(urlopen(req).read().decode())
