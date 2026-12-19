#!/usr/bin/env python3
"""
Downloads the archives of the benchmark from the Hugging Face Hub, checks their SHA-256 and
unpacks them into DATA. Called by data/download_data.sh (which sets the repositories).

The ShapeNet-derived archives are in a gated repository: request access on its page
(accepting the ShapeNet terms of use; approval is automatic) and log in once with
`hf auth login` (or set HF_TOKEN). Archives already present in DATA/.archives are used as
they are, so the data can also be copied there by hand.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile

MINIMAL = ['shapenet850.tar.gz', 'shapenet_removed.tar.gz', 'symmetria_test.tar.gz', 'predictions.tar.gz']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def extract(path, dest):
    with tarfile.open(path) as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(dest, filter='data')
        else:
            tf.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archives', nargs='*', help='archive names (default: the minimal set); "all" for every archive')
    ap.add_argument('--data', required=True)
    ap.add_argument('--list', required=True, help='data/RELEASE_FILES')
    ap.add_argument('--repo_open', required=True)
    ap.add_argument('--repo_shapenet', required=True)
    ap.add_argument('--revision', default=None, help='tag or commit of the dataset repositories')
    opt = ap.parse_args()

    rows = {r[0]: r for r in (l.split() for l in open(opt.list)) if r and not r[0].startswith('#')}
    if opt.archives == ['all']:               # every archive; feature folders only on request (~45 GB)
        want = [n for n, r in rows.items() if r[2] != 'folder']
    elif opt.archives == ['features']:
        want = [n for n, r in rows.items() if r[2] == 'folder']
    else:
        want = opt.archives or MINIMAL
    arch = os.path.join(opt.data, '.archives'); os.makedirs(arch, exist_ok=True)
    repos = {'open': opt.repo_open, 'shapenet': opt.repo_shapenet}
    gated_missing = []
    for name in want:
        if name not in rows:
            sys.exit(f'unknown archive {name} (see {opt.list})')
        _, repo, digest, *_ = rows[name]
        if digest == 'folder':                    # feature folders: files as they are on the Hub
            from huggingface_hub import snapshot_download
            print(f'>>> {name}/  (huggingface.co/datasets/{repos[repo]}; large)')
            snapshot_download(repos[repo], repo_type='dataset', revision=opt.revision, local_dir=opt.data,
                              allow_patterns=[f'{name}/*', f'{name}/**'])
            continue
        path = os.path.join(arch, name)
        if not (os.path.exists(path) and sha256(path) == digest):
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
            rid = repos[repo]
            print(f'>>> {name}  (huggingface.co/datasets/{rid})')
            try:
                got = hf_hub_download(rid, f'archives/{name}', repo_type='dataset', revision=opt.revision)
            except (GatedRepoError, RepositoryNotFoundError) as e:
                if repo == 'shapenet':
                    gated_missing.append(rid)
                    continue
                sys.exit(f'cannot download {name}: {e}')
            except Exception as e:                # network, proxy, missing file...
                sys.exit(f'cannot download {name} from {rid}: {type(e).__name__}: {e}')
            shutil.copyfile(got, path)
        if sha256(path) != digest:
            sys.exit(f'checksum mismatch: {path}')
        extract(path, opt.data)
        print(f'    unpacked {name}')
    if gated_missing:
        rid = gated_missing[0]
        print(f'\nThe ShapeNet-derived archives need access to https://huggingface.co/datasets/{rid}:\n'
              f'  1. open that page logged in to Hugging Face and accept the ShapeNet terms of use\n'
              f'     (non-commercial research and education; approval is automatic);\n'
              f'  2. log in on this machine: hf auth login   (or export HF_TOKEN=...);\n'
              f'  3. run data/download_data.sh again.')
    print('data in', opt.data, ':', ' '.join(sorted(d for d in os.listdir(opt.data) if not d.startswith('.'))))


if __name__ == '__main__':
    main()
