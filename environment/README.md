# Environments

| File | Used by | GPU |
|---|---|---|
| `symbench.yml` | evaluation, analysis, figures, viewer; generalized moments, GISIF, 3DSymm | no |
| `heat_diffusion.yml` | Heat-Diffusion | yes (chamferdist) |
| `zeroshot.yml` | Zero-shot | yes |
| E3Sym | follow the official README of https://github.com/renwuli/e3sym, plus `pip install easydict pyyaml tqdm` | yes |

`exported/` holds the exact environments of the machine where the experiments were run
(`conda env export`, `pip freeze`, GPU and driver), written by `release/collect_from_atocha.sh`:
`PointFlow.yml` (CPU methods, Heat-Diffusion dependencies), `heat_diffusion_venv.txt`
(the virtual environment used for Heat-Diffusion), `Isaac.yml` (Zero-shot, evaluation),
`e3sym.yml`. Use them when a result must be reproduced bit for bit.

The commands that activate each environment are set in `config.sh` (`ACT_*`); set one to
an empty string to use the current interpreter.
