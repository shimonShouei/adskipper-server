"""Shared feature code: 16 kHz mono in -> per-frame features (2 s window, 1 s hop)."""
import os, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# Everything the server WRITES (logs/, feedback, clips, retrained models, reports) lives under DATA_DIR so a container can
# mount one volume. Read-only inputs (feats/, data/labels/, web/) stay next to the code.
DATA_DIR = os.environ.get("ADSKIPPER_DATA_DIR", HERE)
def data_path(*parts, seed=None):
    """DATA_DIR/<parts>. First use seeds it from the copy baked into the image (seed=<path under HERE>), never overwriting."""
    p = os.path.join(DATA_DIR, *parts)
    if seed and DATA_DIR != HERE and not os.path.exists(p):
        import shutil
        os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy2(os.path.join(HERE, seed), p)
    return p
SR = 16000; WIN = 2.0; HOP = 1.0
PANNS_CKPT = os.environ.get("ADSKIPPER_PANNS_CKPT", os.path.join(DATA_DIR, "panns_data", "Cnn14_mAP=0.431.pth"))

def load16k(path, offset=None, duration=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if offset: cmd += ["-ss", str(offset)]
    cmd += ["-i", path]
    if duration: cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0

_mel = None
def light_feats(w):
    """Cheap handcrafted features for one 2 s frame (numpy only): 40 log-mel mean/std + rms stats + flux."""
    global _mel
    n_fft, hop = 512, 256
    if _mel is None:
        import librosa
        _mel = librosa.filters.mel(sr=SR, n_fft=n_fft, n_mels=40).astype(np.float32)
    nfr = 1 + (len(w) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(w[idx] * np.hanning(n_fft).astype(np.float32), axis=1)) ** 2
    M = np.log(S @ _mel.T + 1e-8)
    rms = 10 * np.log10(S.sum(1) + 1e-10)
    flux = np.sqrt((np.diff(M, axis=0).clip(0) ** 2).sum(1))
    return np.concatenate([M.mean(0), M.std(0), [rms.mean(), rms.std(), np.percentile(rms, 10),
                           np.percentile(rms, 90), flux.mean(), flux.std()]]).astype(np.float32)

class Panns:
    def __init__(self, threads=4):
        import torch
        from panns_inference import AudioTagging
        torch.set_num_threads(threads)
        self.at = AudioTagging(checkpoint_path=PANNS_CKPT, device="cpu")
    def embed(self, frames16k):
        """frames16k: (B, 32000) at 16 kHz -> (B, 2048) embedding, (B, 527) clipwise."""
        from scipy.signal import resample_poly
        x = resample_poly(np.asarray(frames16k, np.float32), 2, 1, axis=1).astype(np.float32)
        clip, emb = self.at.inference(x)
        return emb.astype(np.float32), clip.astype(np.float32)

def frame_audio(y):
    n = int(SR * WIN); h = int(SR * HOP)
    if len(y) < n: return np.zeros((0, n), np.float32), np.zeros(0)
    k = 1 + (len(y) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(k)[:, None]
    return y[idx], np.arange(k) * HOP  # frame start times
