# V0.3 recorded media

Actual clean-install LAB-003 observations. MP4 and RRD files are byte-identical copies from verified raw experiments. GIFs use observed PNG frames at 2x simulation speed, with a 50 ms final-frame hold, centisecond timing rounding, resizing and palette quantization. Operator waiting is excluded. No frames or successful actions were generated.

| Trial | Video | 2x preview | Complete original source directory |
| --- | --- | --- | --- |
| lab003-engineering-3000 | [MP4](lab003-engineering-3000.mp4) | [GIF](lab003-engineering-3000-2x.gif) | `evidence/v03-clean-install-online/workspace/runs/20261028T132549Z-lab003-engineering-3000-9d4dbd35` |
| lab003-astra-3000 | [MP4](lab003-astra-3000.mp4) | [GIF](lab003-astra-3000-2x.gif) | `evidence/v03-clean-install-online/workspace/runs/20261028T132949Z-lab003-assistant-3000-5b9ad708` |

[Astra seed 3000 native RRD](lab003-astra-3000.rrd) passed native binary verification. A native viewer was launched separately, but visual native playback remains unverified.

[provenance.json](provenance.json) records source/output SHA-256 values, exact source frames and timing. The [evidence index](../../results/v0.3/README.md) separates all trial families and explains partial exports.

Actual browser screenshots supplement the recorded simulation media:

- [LAB-003 completed experiment in the workbench](workbench-verified.jpg)
- [Installed external package preview after the UI reset fix](external-package-preview.jpg)
- [Verified, compatible external-assistant comparison](workbench-comparison.jpg)

These capture the real interface; they are not generated mockups. The
[browser acceptance notes](../../results/v0.3/browser-acceptance.json) identify
the interactions and distinguish browser playback from unverified native visual playback.
