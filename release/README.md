# Building the release (maintainers)

Run on the machine where the experiments were run (paths in `paths_atocha.sh`):

1. `bash release/make_data_release.sh check` — every source must be OK; fix the entries
   marked VERIFY in `paths_atocha.sh` that are reported MISSING (the check lists the
   `output_*` folders that exist).
2. `bash release/collect_from_atocha.sh` — Zero-shot implementation, E3Sym commit and local
   patch, exported environments, object lists, reference results (`results_paper/`).
   Review what it prints: differences with the code already in the repository, code files
   left untracked in the E3Sym repository, absolute paths, large files.
3. `bash release/make_data_release.sh build /some/dir` — `open/` and `restricted/` archives
   + `MANIFEST.txt`.
4. Publish on the Hugging Face Hub (a token with write access: `hf auth login`):
   ```bash
   python release/upload_to_hf.py --archives /some/dir --namespace <hf user or org> \
       --github_url https://github.com/<user>/symmetry-benchmark --bibtex paper.bib --dry_run
   python release/upload_to_hf.py --archives /some/dir --namespace <hf user or org> \
       --github_url https://github.com/<user>/symmetry-benchmark --bibtex paper.bib
   ```
   It creates `<ns>/symmetry-benchmark` (public) and `<ns>/symmetry-benchmark-shapenet`
   (gated with automatic approval and the form of `data/hf/README_shapenet.md`), both private
   at first; it enables the gate, uploads the dataset cards, terms and archives, and only then
   makes them public. It writes `data/RELEASE_FILES`. Set `HF_NAMESPACE` in `config.sh`.
   Then, with `--features_only`, the Zero-shot feature folders (~45 GB, uploaded from where
   they are; re-running resumes).
5. Check the gate from a browser while logged out (the ShapeNet page must show the form),
   then, on a clean clone: `bash data/download_data.sh && bash experiments/run_all.sh &&
   python tests/compare_results.py` must print OK.
