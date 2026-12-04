#!/usr/bin/env python3
"""Capture agent-visible Git state without modifying the repository.

Run inside each actual trial environment immediately before starting the agent.
Outputs may contain source code and instructions; handle them as trial artifacts.
"""
import argparse
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path


def capture(repo, *args):
    proc = subprocess.run(['git', '-C', str(repo), *args], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=False)
    return {'exit': proc.returncode, 'stdout': proc.stdout.decode('utf-8', 'surrogateescape'),
            'stderr': proc.stderr.decode('utf-8', 'surrogateescape')}


def collect(repo, attachments):
    commands = {
        'head': ['rev-parse', 'HEAD'], 'tree': ['rev-parse', 'HEAD^{tree}'],
        'branch': ['symbolic-ref', '-q', 'HEAD'], 'merge_head': ['rev-parse', '-q', '--verify', 'MERGE_HEAD'],
        'status': ['status', '--porcelain=v2', '-z'], 'diff': ['diff', '--binary', '--no-ext-diff'],
        'cached_diff': ['diff', '--cached', '--binary', '--no-ext-diff'],
        'index': ['ls-files', '--stage', '-z'], 'eol': ['ls-files', '--eol', '-z'],
        'history': ['log', '--all', '--format=%H %P %T'],
        'refs': ['for-each-ref', '--format=%(refname) %(objectname)'],
    }
    result = {'schema': 1, 'git': {k: capture(repo, *v) for k, v in commands.items()},
              'files': {}, 'attachments': {}}
    for root, dirs, names in os.walk(repo, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(root) == repo and d == '.git'))
        for name in sorted(dirs + names):
            path = Path(root) / name
            rel = path.relative_to(repo).as_posix()
            mode = path.lstat().st_mode
            item = {'mode': stat.S_IMODE(mode)}
            if stat.S_ISLNK(mode):
                item.update(type='symlink', target=os.readlink(path))
            elif stat.S_ISREG(mode):
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                item.update(type='file', sha256=digest.hexdigest())
            elif stat.S_ISDIR(mode):
                continue
            else:
                item.update(type='special')
            result['files'][rel] = item
    for name, path in attachments:
        p = Path(path)
        result['attachments'][name] = p.read_text(encoding='utf-8', errors='surrogateescape') if p.is_file() else None
    # The chunk patches are untracked and their contents drive agent decisions.
    for name in ('file_changes.patch', 'all_changes.patch'):
        p = repo / name
        result['attachments']['repo:' + name] = p.read_text(encoding='utf-8', errors='surrogateescape') if p.is_file() else None
    # Relevant per-path attributes and rebase control files are collected explicitly.
    result['git']['attributes'] = _attributes(repo, result['files'])
    gitdir = capture(repo, 'rev-parse', '--absolute-git-dir')
    if gitdir['exit'] == 0:
        directory = Path(gitdir['stdout'].strip())
        for name in ('rebase-merge/git-rebase-todo', 'rebase-apply/next', 'MERGE_MSG'):
            p = directory / name
            result['attachments']['git:' + name] = p.read_text(encoding='utf-8', errors='surrogateescape') if p.is_file() else None
    return result


def _attributes(repo, files):
    proc = subprocess.run(['git', '-C', str(repo), 'check-attr', '--all', '--stdin', '-z'],
                          input=b''.join(os.fsencode(name) + b'\0' for name in files),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return {'exit': proc.returncode, 'stdout': proc.stdout.decode('utf-8', 'surrogateescape'),
            'stderr': proc.stderr.decode('utf-8', 'surrogateescape')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('--attachment', action='append', nargs=2, default=[], metavar=('NAME', 'PATH'),
                        help='include instructions, patch files, etc.; repeat as needed')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.repo.resolve(), args.attachment), indent=2, ensure_ascii=True) + '\n')


if __name__ == '__main__':
    main()
