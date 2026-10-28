# V0.3 evidence index

Partial artifact export: config.json, result.json, manifest.json and frames.json are byte-identical copies. Raw events, most images, reports and recordings remain in the complete local sources. The original manifest was validated against those complete sources before export. Running verify_run on this partial directory cannot reproduce full-source validation.

All 19 complete local manifests and 19 native RRD files were verified before export. Cancellation and deliberate failures are retained. The four families are not pooled.

- [Source hashes, verification and per-run index](index.json)
- [Clean-install commands, wheel hashes and Python -I import proof](clean-install.json)
- [Four-seed external Astra summary](external-assistant-summary.json)
- [Operator launch and context provenance](operator-provenance.json)
- [Final tests, historical preservation and UI wheel comparison](validation.json)
- [Actual browser walkthrough](browser-acceptance.json)
- [HTTP verification and read-only/security checks](http-acceptance.json)
- [Actual video, 2x GIF and native RRD media](../../media/v0.3/README.md)

The clean-wheel engineering acceptance passed 7 runs. The external Astra protocol contains 4 scored trials and 4 successes. Complete seed, identity, physics and zero-API-call gates passed. This is an external Codex-session experiment, not an official paid-API benchmark. Model identity and context isolation rely on the separately recorded launch provenance, not API response attestation.

The later frontend/state patch and browser walkthrough are separately documented by the release owner. Original acceptance wheel hashes and run records remain unchanged. Native binary verification passed; visual native playback remains unverified.

| Family | Scenario | Seed | Outcome | Steps | Partial artifact export |
| --- | --- | --- | --- | --- | --- |
| development | lab003 | 3000 | success | 8,574 | [20261028T130428Z-lab003-engineering-3000-8530a822](runs/development/20261028T130428Z-lab003-engineering-3000-8530a822/README.md) |
| development | lab003 | 3001 | success | 9,386 | [20261028T130629Z-lab003-engineering-3001-9b585468](runs/development/20261028T130629Z-lab003-engineering-3001-9b585468/README.md) |
| development | lab003 | 3002 | success | 8,530 | [20261028T130801Z-lab003-engineering-3002-afc99023](runs/development/20261028T130801Z-lab003-engineering-3002-afc99023/README.md) |
| development | lab003 | 3000 | task_failure | 9,880 | [20261028T130838Z-lab003-engineering-3000-a04014b8](runs/development/20261028T130838Z-lab003-engineering-3000-a04014b8/README.md) |
| development | lab003 | 3003 | success | 9,401 | [20261028T130939Z-lab003-engineering-3003-41de5f04](runs/development/20261028T130939Z-lab003-engineering-3003-41de5f04/README.md) |
| development | lab003 | 3000 | task_failure | 9,880 | [20261028T131411Z-lab003-engineering-3000-02ea50b7](runs/development/20261028T131411Z-lab003-engineering-3000-02ea50b7/README.md) |
| workbench-ui | lab002 | 2000 | cancelled | 1,540 | [20261028T130653Z-lab002-engineering-2000-dfe83053](runs/workbench-ui/20261028T130653Z-lab002-engineering-2000-dfe83053/README.md) |
| workbench-ui | lab002 | 2000 | success | 4,495 | [20261028T131007Z-lab002-engineering-2000-c52b88c6](runs/workbench-ui/20261028T131007Z-lab002-engineering-2000-c52b88c6/README.md) |
| clean-install-engineering | lab001 | 1000 | success | 8,318 | [20261028T132337Z-lab001-engineering-1000-14c72231](runs/clean-install-engineering/20261028T132337Z-lab001-engineering-1000-14c72231/README.md) |
| clean-install-engineering | lab002 | 2000 | success | 4,495 | [20261028T132500Z-lab002-engineering-2000-878f23dd](runs/clean-install-engineering/20261028T132500Z-lab002-engineering-2000-878f23dd/README.md) |
| clean-install-engineering | lab003 | 3000 | success | 8,574 | [20261028T132549Z-lab003-engineering-3000-9d4dbd35](runs/clean-install-engineering/20261028T132549Z-lab003-engineering-3000-9d4dbd35/README.md) |
| clean-install-engineering | lab003 | 3001 | success | 9,386 | [20261028T132725Z-lab003-engineering-3001-b64e4450](runs/clean-install-engineering/20261028T132725Z-lab003-engineering-3001-b64e4450/README.md) |
| clean-install-engineering | lab003 | 3002 | success | 8,530 | [20261028T132900Z-lab003-engineering-3002-07a1c590](runs/clean-install-engineering/20261028T132900Z-lab003-engineering-3002-07a1c590/README.md) |
| independent-astra | lab003 | 3000 | success | 8,575 | [20261028T132949Z-lab003-assistant-3000-5b9ad708](runs/independent-astra/20261028T132949Z-lab003-assistant-3000-5b9ad708/README.md) |
| independent-astra | lab003 | 3001 | success | 9,384 | [20261028T132957Z-lab003-assistant-3001-a350644f](runs/independent-astra/20261028T132957Z-lab003-assistant-3001-a350644f/README.md) |
| independent-astra | lab003 | 3002 | success | 8,532 | [20261028T133005Z-lab003-assistant-3002-3547f4a9](runs/independent-astra/20261028T133005Z-lab003-assistant-3002-3547f4a9/README.md) |
| clean-install-engineering | lab003 | 3003 | success | 9,401 | [20261028T133022Z-lab003-engineering-3003-e3861491](runs/clean-install-engineering/20261028T133022Z-lab003-engineering-3003-e3861491/README.md) |
| clean-install-engineering | external-relocation | 4000 | success | 4,472 | [20261028T133212Z-external-relocation-engineering-4000-802785f3](runs/clean-install-engineering/20261028T133212Z-external-relocation-engineering-4000-802785f3/README.md) |
| independent-astra | lab003 | 3003 | success | 9,403 | [20261028T133557Z-lab003-assistant-3003-4e19d7da](runs/independent-astra/20261028T133557Z-lab003-assistant-3003-4e19d7da/README.md) |

Export command: `.venv/bin/python scripts/export_v03_evidence.py`. The exporter reads complete retained sources and refuses to overwrite differing public artifacts. public-actions.json selects public tool events with original event hashes and source events-file SHA-256; it cannot independently validate the omitted event chain.
