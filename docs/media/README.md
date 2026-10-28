# Recorded LAB-001 demo

These files show an actual MuJoCo experiment controlled through the external
visual bridge by a GPT-6 Astra Codex agent. They contain no generated or staged
simulation frames. The selected trial is seed **1000**, run
`20261028T073946Z-assistant-1000-a2130609`.

| File | What it contains |
| --- | --- |
| [lab001-astra-demo.mp4](lab001-astra-demo.mp4) | Complete 41.70-second replay, 640 x 480, H.264/yuv420p, 20 fps, about 1.33 MB. |
| [lab001-astra-preview.gif](lab001-astra-preview.gif) | Complete 2x-speed preview, 20.90 seconds, 480 x 360, 10 fps, about 5.52 MB. |
| [lab001-astra-poster.png](lab001-astra-poster.png) | Unmodified first camera observation. |
| [lab001-astra-final.png](lab001-astra-final.png) | Unmodified final camera observation. |
| [provenance.json](provenance.json) | Source identity, timings, SHA-256 hashes and media verification details. |

## Playback timing

The MP4 follows **simulation time**, not experiment wall time. The trial used
8,327 physical steps at 5 ms each: **41.635 simulated seconds**. It took
**131.990 wall seconds**, including **51.325 seconds waiting for external visual
decisions**. Waiting covers reasoning, tools and transport together; it is not
measured model inference latency. The camera replay omits these waits.

The original recorder sampled actual timestamped observations at 20 fps, holding
the last observed image between captures. The 41.70-second media duration includes
the resulting frame quantization. The GIF shows the entire MP4 at approximately
2x simulation speed with spatial and color reduction for README display; it does
not skip a selected middle section or introduce synthesized intermediate frames.

The published MP4 only relocates its metadata to the beginning (`faststart`),
without re-encoding. Its complete decoded pixel stream was checked against the
original video and is identical. All GIF frames were decoded, and its final
frame and the original start/end images were visually inspected.

## Experiment scope

This trial contains four actual external decisions: pick/place the red vial,
then pick/place the blue vial. Both vials passed the independent physical scorer.
It is one of ten successful fixed-seed external-assistant trials; the result is
not a live Responses API benchmark. The operator began without inherited
conversation context and retained its own history across those ten trials.

See the [execution report](../execution-report.md) and
[ten-trial summary](../../evidence/astra-external-aggregate.json) for aggregate
results and the disclosed Rerun finalization reconciliation. The raw trial files
were not modified for this media export. Full raw runs are retained locally and
excluded from the source repository.

## Reproducing the exports

With the raw trial directory available and FFmpeg on `PATH`:

```bash
RUN=runs/20261028T073946Z-assistant-1000-a2130609
ffmpeg -i "$RUN/video.mp4" -c copy -movflags +faststart docs/media/lab001-astra-demo.mp4
ffmpeg -i "$RUN/video.mp4" \
  -vf 'setpts=PTS/2,fps=10,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3' \
  -loop 0 docs/media/lab001-astra-preview.gif
cp "$RUN/frames/000000.png" docs/media/lab001-astra-poster.png
cp "$RUN/frames/000420.png" docs/media/lab001-astra-final.png
```

The export was verified with the FFmpeg 7.0.2 binary supplied by the project's
`imageio-ffmpeg` dependency. Asset attribution is in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
