"""Independent CTC timing plus RMS measurements from real AISHELL-3 recordings."""
import sys,os,hashlib,json, itertools,time, wave, re
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
BASE=Path(__file__).resolve().parent
LAB=BASE.parents[1]
sys.path.insert(0,str(BASE/'packages'))
import onnxruntime as ort
import kaldi_native_fbank as knf


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def setup():
    model=BASE/'aligner/model.int8.onnx'
    vocab=BASE/'aligner/tokens.txt'
    assert sha(model)=='cbc933d1adb02dcea70a94fd7eb5b0e05e781d3618d4b8678dd56e0b2e2bc7e3'
    assert sha(vocab)=='d65dc9f50867a5f1170fd1c795ba1416d33fe23e2c5929aa0b3634e37ec1e634'
    tokens={line.split()[0]:int(line.split()[1]) for line in vocab.read_text(encoding='utf8').splitlines()}
    options=ort.SessionOptions()
    options.inter_op_num_threads=1
    options.intra_op_num_threads=2
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    sess=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    return sess,tokens


def samples(path):
    with wave.open(str(path)) as handle:
        assert (handle.getnchannels(),handle.getsampwidth(),handle.getframerate())==(1,2,44100)
        signal=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2')
        assert len(signal)==handle.getnframes()
    return resample_poly(signal.astype(np.float32),160,441)


def ctc(sess,pcm):
    opts=knf.FbankOptions()
    opts.frame_opts.dither=0
    opts.frame_opts.snip_edges=False
    opts.frame_opts.samp_freq=16000
    opts.mel_opts.num_bins=80
    bank=knf.OnlineFbank(opts)
    bank.accept_waveform(16000,pcm.tolist())
    bank.input_finished()
    x=np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    x=(x-x.mean(axis=0))/(x.std(axis=0)+1e-5)
    return sess.run(None,{'audio_signal':x.T[None], 'length':np.array([len(x)],dtype=np.int64)})[0][0]

