---
pretty_name: "3D Symmetry Detection Benchmark — ShapeNet subsets"
license: other
license_name: shapenet-terms-of-use
license_link: https://www.shapenet.org/terms
viewer: false
tags:
  - 3d
  - point-cloud
  - symmetry-detection
  - shapenet
size_categories:
  - n<1K
extra_gated_heading: "Accept the ShapeNet Terms of Use to access these data"
extra_gated_prompt: >-
  These point clouds are sampled from 3D models of ShapeNetCore (Princeton University and
  Stanford University) and are distributed under the
  [ShapeNet Terms of Use](https://www.shapenet.org/terms). By requesting access you agree
  to those terms: you will use the data only for non-commercial research and educational
  purposes, you will give access to research associates and colleagues only if they first
  agree to the same terms, and, if you are employed by a for-profit entity, your employer
  is also bound by them.
extra_gated_fields:
  Full name: text
  Affiliation: text
  Advisor / PI: text
  I will use these data only for non-commercial research and educational purposes: checkbox
  I agree to the ShapeNet Terms of Use linked above: checkbox
extra_gated_button_content: "Accept the terms and access the data"
---

# 3D Symmetry Detection Benchmark — ShapeNet subsets

ShapeNet part of the benchmark of the paper *3D Symmetry Detection: A Survey and Benchmark*
(Computers & Graphics). Code, evaluation and experiments: {GITHUB_URL}.
The other data of the benchmark (Symmetria, predictions of the six methods, features,
checkpoints) are openly available at https://huggingface.co/datasets/{REPO_OPEN}.

| File | Content |
|---|---|
| `archives/shapenet850.tar.gz` | curated ShapeNet subset: 850 objects, `shapenet850/todo/<name>.xz` (10,000 points sampled on the surface, randomly rotated) and `<name>-sym.txt` (reflection planes) |
| `archives/shapenet_removed.tar.gz` | the 142 removed objects with a usable annotation (75 borderline, 67 corrected), same layout |
| `TERMS_SHAPENET.md` | terms of use of these files |
| `MANIFEST.txt` | SHA-256 checksums |

The objects are the 1,000 test objects of PRS-Net, curated as described in the paper. They
cannot be regenerated from the ShapeNet meshes with the same random rotations, which is why
the point clouds themselves are distributed here.

## Download

Request access on this page (approval is automatic once you accept the terms), then, with
the code repository:

```bash
hf auth login            # or: huggingface-cli login, or export HF_TOKEN=...
bash data/download_data.sh
```

## Format

`<name>.xz`: lzma-compressed text, one point `x y z` per line. `<name>-sym.txt`: number of
planes, then `plane nx ny nz px py pz` (plane with unit normal n through the point p).

## Citation

Please cite the paper and ShapeNet:

```bibtex
{PAPER_BIBTEX}

@techreport{shapenet2015,
  title       = {{ShapeNet: An Information-Rich 3D Model Repository}},
  author      = {Chang, Angel X. and Funkhouser, Thomas and Guibas, Leonidas and Hanrahan, Pat and
                 Huang, Qixing and Li, Zimo and Savarese, Silvio and Savva, Manolis and Song, Shuran and
                 Su, Hao and Xiao, Jianxiong and Yi, Li and Yu, Fisher},
  number      = {arXiv:1512.03012},
  institution = {Stanford University, Princeton University, Toyota Technological Institute at Chicago},
  year        = {2015}
}
```
