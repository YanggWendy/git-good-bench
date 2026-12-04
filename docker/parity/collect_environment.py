#!/usr/bin/env python3
"""Capture a credential-free runtime manifest from inside a trial environment."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
from pathlib import Path


def run(*args):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, timeout=10, check=False)
        return {'exit': p.returncode, 'output': p.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'exit': None, 'error': type(exc).__name__}


def probe(host):
    """Whether a name resolves and TCP 443 opens, as a command of the agent would find it."""
    result = {'resolves': False, 'connects': False}
    try:
        socket.getaddrinfo(host, 443)
        result['resolves'] = True
    except OSError:
        pass
    try:
        socket.create_connection((host, 443), timeout=8).close()
        result['connects'] = True
    except OSError:
        pass
    return result


def collect(probe_hosts=()):
    tools = ('python', 'python3', 'git', 'git-lfs', 'sh', 'bash', 'curl', 'rg', 'ps', 'patch', 'uv', 'gcc',
             'make', 'mini-swe-agent', 'vim', 'nano', 'less', 'jq', 'wget')
    manifest = {'schema': 1, 'platform': {'system': platform.system(), 'machine': platform.machine(),
                                         'release': platform.release()},
                'tools': {}, 'packages': {}, 'git_config': {}, 'limits': {}, 'environment': {}}
    # Compare selected behavior-affecting values without persisting their
    # contents. Proxy URLs and paths can contain credentials.
    for name in ('GIT_LFS_SKIP_SMUDGE', 'PATH', 'HOME', 'LANG', 'LC_ALL', 'TZ', 'SHELL',
                 'MSWEA_CONFIGURED', 'MSWEA_COST_TRACKING', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
        value = os.environ.get(name)
        manifest['environment'][name] = hashlib.sha256(value.encode()).hexdigest() if value is not None else None
    for tool in tools:
        path = shutil.which(tool)
        manifest['tools'][tool] = {'path': path, 'version': run(tool, '--version') if path else None}
    # Harbor installs the agent in uv's isolated tool environment, not the
    # interpreter executing this collector. Read its interpreter explicitly.
    agent = shutil.which('mini-swe-agent')
    if not agent:
        candidate = Path.home() / '.local' / 'bin' / 'mini-swe-agent'
        agent = str(candidate) if candidate.is_file() else None
    tool_python = Path(agent).resolve().parent / 'python' if agent else None
    manifest['agent_toolchain'] = None
    if tool_python and tool_python.is_file():
        code = ("import importlib.metadata as m,json,sys; "
                "print(json.dumps({'python':sys.version.split()[0],"
                "'packages':{d.metadata.get('Name').lower():d.version for d in m.distributions() "
                "if d.metadata.get('Name')}}))")
        result = run(str(tool_python), '-c', code)
        if result.get('exit') == 0:
            try:
                manifest['agent_toolchain'] = json.loads(result['output'])
            except (ValueError, KeyError):
                pass
    packages = (manifest['agent_toolchain'] or {}).get('packages', {})
    for package in ('mini-swe-agent', 'litellm'):
        manifest['packages'][package] = packages.get(package)
    # Allowlist only: arbitrary Git config can contain access tokens.
    for name in ('core.abbrev', 'core.autocrlf', 'core.eol', 'core.filemode', 'core.symlinks',
                 'filter.lfs.clean', 'filter.lfs.smudge', 'filter.lfs.process', 'filter.lfs.required',
                 'merge.renormalize', 'merge.conflictstyle'):
        value = run('git', 'config', '--show-origin', '--get-all', name)
        # Filter commands are arbitrary and can include credentials. Retain a
        # fingerprint for comparison, never the configured value itself.
        output = value.pop('output', None)
        value['sha256'] = hashlib.sha256(output.encode()).hexdigest() if output is not None else None
        manifest['git_config'][name] = value
    for name in ('cpu.max', 'memory.max', 'pids.max'):
        p = Path('/sys/fs/cgroup') / name
        manifest['limits'][name] = p.read_text().strip() if p.is_file() else None
    manifest['limits']['cpu_count'] = os.cpu_count()
    manifest['limits']['root_filesystem'] = run('df', '-Pk', '/')
    # Names only: values can be credentials.
    manifest['environment_names'] = sorted(os.environ)
    manifest['process'] = {'uid': os.getuid(), 'cwd_name': Path.cwd().name, 'umask': oct(os.umask(0o022)),
                           'shell': run('sh', '-c', 'readlink /proc/$$/exe')}
    os_release = Path('/etc/os-release')
    manifest['os_release'] = os_release.read_text() if os_release.is_file() else None
    packages = run('dpkg-query', '-W', '-f', '${Package} ${Version}\n')
    manifest['system_packages'] = (dict(line.split(' ', 1) for line in packages['output'].splitlines() if ' ' in line)
                                   if packages.get('exit') == 0 else None)
    manifest['network'] = {host: probe(host) for host in probe_hosts}
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe-host', action='append', default=[],
                        help='record whether this host resolves and accepts TCP 443; repeat as needed')
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.probe_host), indent=2) + '\n')


if __name__ == '__main__':
    main()
