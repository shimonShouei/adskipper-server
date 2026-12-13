"""How many CPU cores does CNN14 need for N live streams? Run on the laptop AND on the candidate VM.

    # inside the server's own venv/image (panns_inference reads $HOME/panns_data/class_labels_indices.csv at import time
    # and shells out to wget if it is missing: point HOME at a dir that has it, e.g. HOME=<server>/.home)
    HOME=<server>/.home python -I bench_cnn14.py --ckpt /data/models/Cnn14_mAP=0.431.pth --window-s 2 --hop-s 1 \\
        --streams 3 --threads 2 --target-cores 2

server.py really does: 16 kHz mono PCM -> resample_poly x2 -> 32 kHz, 2 s window, 1 s hop, ONE batched forward per tick over every
pending frame (3 in steady state; ~8 when 103FM's CDN delivers a ~6 s burst; up to 45 after a stall). So run --streams 3, 8 and 45.
This script times only the CNN14 forward; tools/bench_real_pipeline.py adds the resample, scaler+LR and fingerprint matcher.

Use the window/hop/sample-rate your server.py really uses. Output:
  cores_used  = CPU-seconds burned per hop / hop length  (how many cores the 3 streams keep busy)
  headroom    = hop length / wall time per hop           (>= 2.0 is the go/no-go bar)

--save-embedding out.npy writes the embedding of a fixed, seeded input. Run it on x86 and ARM and compare with
--compare a.npy b.npy: cosine > 0.9999 means the x86-trained classifier is safe to use on ARM.
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np


def compare(a_path: str, b_path: str) -> None:
    a, b = np.load(a_path).ravel(), np.load(b_path).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"cosine={cos:.7f}  max_abs_diff={float(np.max(np.abs(a - b))):.2e}")
    sys.exit(0 if cos > 0.9999 else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--sr", type=int, default=32000)
    ap.add_argument("--window-s", type=float, default=2.0)
    ap.add_argument("--hop-s", type=float, default=1.0)
    ap.add_argument("--streams", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="server.py runs torch with 2 threads (TORCH_NUM_THREADS)")
    ap.add_argument("--target-cores", type=int, default=os.cpu_count(),
                    help="cores of the machine you are deciding about (the VM: 2). The go/no-go bar is 60%% of THIS, not of the host running the bench")
    ap.add_argument("--wav", help="16 kHz mono wav of real audio, used for --save-embedding (noise is a weak cross-arch check)")
    ap.add_argument("--no-batch", action="store_true", help="one forward per stream instead of one batch")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--save-embedding")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
    if not args.ckpt:
        ap.error("--ckpt is required")

    import torch
    from panns_inference.models import Cnn14

    torch.set_num_threads(args.threads)
    model = Cnn14(sample_rate=args.sr, window_size=1024, hop_size=320, mel_bins=64,
                  fmin=50, fmax=14000, classes_num=527)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)  # your own trusted file
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()

    n = int(args.window_s * args.sr)
    rng = np.random.RandomState(1234)  # identical input on every machine
    audio = torch.from_numpy((rng.randn(args.streams, n) * 0.1).astype(np.float32))

    def one_hop():
        with torch.inference_mode():
            if args.no_batch:
                return [model(audio[i:i + 1])["embedding"] for i in range(args.streams)]
            return model(audio)["embedding"]

    if args.save_embedding:
        x = audio[:1]
        if args.wav:
            import wave
            from scipy.signal import resample_poly  # same 16k->32k step as common.Panns.embed
            with wave.open(args.wav, "rb") as w:
                assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16 kHz mono"
                y16 = np.frombuffer(w.readframes(int(args.window_s * 16000)), np.int16).astype(np.float32) / 32768
            x = torch.from_numpy(resample_poly(y16, 2, 1).astype(np.float32))[None]
        with torch.inference_mode():
            emb = model(x)["embedding"].numpy()
        np.save(args.save_embedding, emb)
        print(f"saved embedding {emb.shape} -> {args.save_embedding}")

    for _ in range(5):  # warm-up
        one_hop()

    walls, cpus = [], []
    for _ in range(args.iters):
        w0, c0 = time.perf_counter(), time.process_time()  # process_time counts all threads
        one_hop()
        walls.append(time.perf_counter() - w0)
        cpus.append(time.process_time() - c0)

    wall_p50, wall_p95 = statistics.median(walls), sorted(walls)[int(0.95 * len(walls)) - 1]
    cores_used = statistics.mean(cpus) / args.hop_s
    headroom = args.hop_s / wall_p95
    print(f"host={platform.machine()} torch={torch.__version__} threads={args.threads} "
          f"streams={args.streams} window={args.window_s}s hop={args.hop_s}s batch={not args.no_batch}")
    print(f"wall per hop: p50={wall_p50 * 1000:.0f} ms  p95={wall_p95 * 1000:.0f} ms")
    print(f"cores_used={cores_used:.2f}  headroom(p95)={headroom:.1f}x  (bench host has {os.cpu_count()} cores; target {args.target_cores})")
    ok = headroom >= 2.0 and cores_used <= 0.6 * args.target_cores
    print("VERDICT:", "GO" if ok else "NO-GO (lengthen hop, batch, or pick a bigger box)")


if __name__ == "__main__":
    main()
