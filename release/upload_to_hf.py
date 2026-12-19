#!/usr/bin/env python3
"""
Publishes the data of the benchmark on the Hugging Face Hub, as two dataset repositories:

  <namespace>/symmetry-benchmark           public: Symmetria, predictions, features, checkpoint
  <namespace>/symmetry-benchmark-shapenet  gated, automatic approval: the ShapeNet-derived
                                           archives; users must accept the ShapeNet terms
                                           (fields of the form in data/hf/README_shapenet.md)

Input: the folder written by `release/make_data_release.sh build OUTDIR`
(OUTDIR/open/, OUTDIR/restricted/, OUTDIR/MANIFEST.txt).

  pip install -U huggingface_hub && hf auth login       # a token with write access
  python release/upload_to_hf.py --archives OUTDIR --namespace <user-or-org> \
      --github_url https://github.com/<user>/symmetry-benchmark --dry_run   # shows what it will do
  python release/upload_to_hf.py --archives OUTDIR --namespace <user-or-org> --github_url ...
  # later (long: ~45 GB), the Zero-shot features, straight from their folders (OUTDIR/features.txt):
  python release/upload_to_hf.py --archives OUTDIR --namespace <user-or-org> --github_url ... --features_only
  (re-running resumes: files already on the Hub are not uploaded again)

The repositories are created private, the gate is enabled, the files are uploaded, and only
then are they made public (unless --keep_private), so the ShapeNet files are never public
without the gate. Writes data/RELEASE_FILES (archive, repository, SHA-256, size) and prints
the line to put in config.sh.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')


def card(template, opt, bibtex):
    text = open(os.path.join(REPO, 'data', 'hf', template)).read()
    return (text.replace('{GITHUB_URL}', opt.github_url)
                .replace('{REPO_OPEN}', f'{opt.namespace}/{opt.repo_open}')
                .replace('{REPO_SHAPENET}', f'{opt.namespace}/{opt.repo_shapenet}')
                .replace('{PAPER_BIBTEX}', bibtex))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archives', required=True, help='OUTDIR of make_data_release.sh build')
    ap.add_argument('--namespace', required=True, help='Hugging Face user or organization')
    ap.add_argument('--github_url', required=True)
    ap.add_argument('--repo_open', default='symmetry-benchmark')
    ap.add_argument('--repo_shapenet', default='symmetry-benchmark-shapenet')
    ap.add_argument('--bibtex', help='file with the BibTeX entry of the paper')
    ap.add_argument('--approval', choices=['auto', 'manual'], default='auto')
    ap.add_argument('--keep_private', action='store_true', help='leave both repositories private')
    ap.add_argument('--features_only', action='store_true',
                    help='only upload the Zero-shot feature folders listed in OUTDIR/features.txt')
    ap.add_argument('--dry_run', action='store_true')
    opt = ap.parse_args()

    manifest = os.path.join(opt.archives, 'MANIFEST.txt')
    rows = [l.split() for l in open(manifest) if l.strip() and not l.startswith('#')]
    bibtex = open(opt.bibtex).read().strip() if opt.bibtex else '% citation of the paper (to be added)'
    repos = {'shapenet': f'{opt.namespace}/{opt.repo_shapenet}', 'open': f'{opt.namespace}/{opt.repo_open}'}
    sub = {'shapenet': 'restricted', 'open': 'open'}
    feats = [l.split() for l in open(os.path.join(opt.archives, 'features.txt'))] \
        if os.path.exists(os.path.join(opt.archives, 'features.txt')) else []
    rows_arch = [r for r in rows if r[2] != 'folder']
    plan = {k: [r for r in rows_arch if r[1] == k] for k in repos}
    if opt.features_only:
        for name, folder in feats:
            n = sum(len([f for f in fs if f.endswith('.npz')]) for _, _, fs in os.walk(folder))
            print(f'{repos["open"]}: zeroshot_features/{name}  <- {folder} ({n} .npz)')
        if opt.dry_run:
            return
        from huggingface_hub import HfApi
        api = HfApi()
        for name, folder in feats:
            print(f'uploading zeroshot_features/{name} ...', flush=True)
            api.upload_folder(folder_path=folder, path_in_repo=f'zeroshot_features/{name}', repo_id=repos['open'],
                              repo_type='dataset', allow_patterns=['*.npz', '**/*.npz'],
                              commit_message=f'Zero-shot features: {name}')
        print('done')
        return
    for k, rid in repos.items():
        print(f'{rid} ({"gated, " + opt.approval + " approval" if k == "shapenet" else "public"}):')
        for r in plan[k]:
            path = os.path.join(opt.archives, sub[k], r[0])
            print(f'  archives/{r[0]:42s} {r[3] if len(r) > 3 else "":>6s}  {"OK" if os.path.exists(path) else "MISSING"}')
    if opt.dry_run:
        print('\n(dry run: nothing uploaded)')
        return

    from huggingface_hub import HfApi
    api = HfApi()
    print('\nlogged in as', api.whoami()['name'])
    for k, rid in repos.items():
        api.create_repo(rid, repo_type='dataset', private=True, exist_ok=True)
        if k == 'shapenet':                       # gate first, before anything is public
            api.update_repo_settings(rid, repo_type='dataset', gated=opt.approval)
        api.upload_file(path_or_fileobj=card(f'README_{k}.md', opt, bibtex).encode(), path_in_repo='README.md',
                        repo_id=rid, repo_type='dataset', commit_message='Dataset card')
        if k == 'shapenet':
            api.upload_file(path_or_fileobj=os.path.join(REPO, 'data', 'TERMS_SHAPENET.md'),
                            path_in_repo='TERMS_SHAPENET.md', repo_id=rid, repo_type='dataset')
        lines = ''.join(' '.join(r) + '\n' for r in plan[k])
        api.upload_file(path_or_fileobj=lines.encode(), path_in_repo='MANIFEST.txt', repo_id=rid, repo_type='dataset')
        api.upload_folder(folder_path=os.path.join(opt.archives, sub[k]), path_in_repo='archives', repo_id=rid,
                          repo_type='dataset', commit_message='Data archives')
        print(f'uploaded {rid}')
    if not opt.keep_private:
        for k, rid in repos.items():
            api.update_repo_settings(rid, repo_type='dataset', private=False)
        info = api.dataset_info(repos['shapenet'])
        print('public; gate of', repos['shapenet'], '=', getattr(info, 'gated', '?'))
        if getattr(info, 'gated', None) in (None, False):
            sys.exit('ERROR: the ShapeNet repository is not gated; enable it in its Settings before announcing it')

    out = os.path.join(REPO, 'data', 'RELEASE_FILES')
    with open(out, 'w') as fh:
        fh.write('# archive  repository  sha256  size   (written by release/upload_to_hf.py)\n')
        for r in rows:
            fh.write(' '.join(r) + '\n')
    print(f'\nwrote {out}; set in config.sh:  HF_NAMESPACE=${{HF_NAMESPACE:-{opt.namespace}}}')


if __name__ == '__main__':
    main()
