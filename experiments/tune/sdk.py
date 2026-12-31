import json,os,subprocess,sys,tempfile
from common import *
package=MODELS.parent/'.venv/Lib/site-packages/neutts'
meta=json.loads((package/'voices/voices.json').read_text(encoding='utf8'))['mei']
folder=HERE/'ascend' if '--mixed' in sys.argv else HERE
base=folder/'candidate'
env=dict(os.environ,TTS_LIBRARY=str(package/'neutts.dll'),TTS_BACKBONE=str(base/BACKBONE),TTS_DECODER=str(base/DECODER),TTS_VOICE=str(package/'voices/mei.mtv'),TTS_DATA=str(package/'neutts-data'),TTS_VOICE_LANGUAGE=meta['language'],TTS_TRANSCRIPT=meta['transcript'])
assert sha(base/BACKBONE)==json.loads((folder/'training.json').read_text())['summary']['sha']
assert sha(package/'neutts.dll')=='33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
subprocess.run(['cargo','test','--locked','-p','speech-tts','--features','neutts','--test','local_neutts','--','--ignored'],env=env,check=True)
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    out=Path(tmp)/'output.wav'
    result=subprocess.run([str(ROOT/'target/debug/speech.exe'),'tts','--text','请检查 API 的响应。','--lang','zh','--output',str(out),'--normalise','--seed','42'],env=env,encoding='utf8',capture_output=True,check=True)
    events=[json.loads(line) for line in result.stdout.splitlines()]
    assert events[-1]['type']=='final' and events[-1]['frames']>0
    print(events[-1]);write_json(folder/'cli.json',dict(model=sha(base/BACKBONE),wav=sha(out),events=events))
