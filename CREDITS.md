# Credits

External code and data used in this project. Update whenever code is reused or adapted.

| Source | URL | License | Used for | Reused / changed |
|---|---|---|---|---|
| Lu et al., AAAI 2022 (fair conformal prediction) | https://github.com/clu5/AAAI-22 | No license file (all rights reserved by default) | Checking Mondrian CP results | Reference only — do not copy code |
| Kalb et al. (Revisiting skin tone fairness / ITA) | https://github.com/tkalbl/RevisitingSkinToneFairness | CC BY-NC-ND 3.0 (no derivatives) | ITA computation approach | Read only. `src/ita.py` is our own implementation of the published idea (border patches, max ITA; Kinyanjui et al. thresholds); no code copied |
| Angelopoulos et al. (RAPS) | https://github.com/aangelopoulos/conformal_classification | MIT | APS / RAPS scores | Read only to cross-check the score definition; `src/conformal.py` written from the papers |
| Groh et al. (Fitzpatrick17k) | https://github.com/mattgroh/fitzpatrick17k | CC BY-NC-SA 3.0 (stated in README) | Dataset CSV and image URLs | Data only. Full image set available from the authors via the request form in their README (links in the CSV are partly broken) |

## AI assistance

Parts of the code were written with AI assistance and reviewed line by line.
