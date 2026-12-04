"""CLI coding agents that run inside the scenario container.

The baseline agent of the paper (an early internal version of Koog with custom
Git tools) is not part of the release. The agents in this module stand in for
it: each one is a shell command executed with ``docker exec`` in the container
prepared by ``ScenarioEnvironmentManager``. The agent reads its prompt from a
file that is shared with the container and works directly in the checkout; the
environment setup and the evaluation are not touched.
"""
import json
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

# Identical to the flags Harbor's codex agent uses, so that both sides of a
# parity experiment run the agent in the same way.
CODEX_EXEC_FLAGS = ('--dangerously-bypass-approvals-and-sandbox --skip-git-repo-check '
                    '--json --enable unified_exec')


# Kills every process of the container except its init process and the killing
# shell. Reads /proc, so it does not need procps in the image.
KILL_ALL_PROCESSES = ('for d in /proc/[0-9]*; do p=${d#/proc/}; '
                      '[ "$p" -ne 1 ] && [ "$p" -ne $$ ] && kill -9 "$p" 2>/dev/null; done; true')


SUBMIT_COMMAND = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'


def task_config_yaml(task: str) -> str:
    """A mini-swe-agent config file that holds the task.

    ``--task=<text>`` is one command line argument, and Linux limits one
    argument to 128 KB; some prompts are longer. mini-swe-agent reads
    ``run.task`` of a config file the same way (``minisweagent/run/mini.py``).
    """
    import yaml

    text = yaml.safe_dump({'run': {'task': task}}, allow_unicode=True)
    if yaml.safe_load(text)['run']['task'] != task:
        raise ValueError('the task text does not survive the YAML file')
    return text


def without_leading_blank_lines(prompt: str) -> str:
    """The prompt as Harbor hands an instruction to its agent.

    Harbor drops the blank lines an instruction starts with (``strip_canary`` in
    ``harbor/models/task/task.py``); the interactive rebase prompt starts with one.
    """
    lines = prompt.split('\n')
    first = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    return '\n'.join(lines[first:])


def deterministic_outputs(commands: List[str]) -> List[dict]:
    """Answers for mini-swe-agent's deterministic test model: one command per step, then submit."""
    return [{'role': 'assistant', 'content': f'Step {i}.',
             'extra': {'actions': [{'command': command}], 'cost': 0.0, 'timestamp': 0}}
            for i, command in enumerate([*commands, SUBMIT_COMMAND], start=1)]


@dataclass
class AgentRun:
    agent: str
    exit_code: Optional[int]
    timed_out: bool
    duration_s: float
    output_tail: str


class CliAgent:
    """Base class: a shell command that works on the checkout inside the container."""

    name = 'cli-agent'

    def __init__(self, timeout_s: int = 1800):
        self.timeout_s = timeout_s

    def describe(self) -> Dict[str, object]:
        return {'agent': self.name, 'timeout_s': self.timeout_s}

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        """
        Args:
            prompt_file: Path of the prompt inside the container.
            log_dir: Directory inside the container where the agent may write its logs.
            scenario: The scenario the agent is run on (only used by the oracle).

        Returns:
            str: A bash script to execute in the repository working directory.
        """
        raise NotImplementedError

    def kill_command(self) -> str:
        """Bash command that stops a still running agent after a timeout."""
        return 'true'

    def environment(self) -> Dict[str, str]:
        """Variables set for the agent process in addition to the ones of ``env_file``."""
        return {}

    def run(self, container_id: str, workdir: str, prompt_file: str, log_dir: str, scenario: dict,
            env_file: Optional[str] = None, host_prompt_file: Optional[str] = None,
            host_log_dir: Optional[str] = None) -> AgentRun:
        """
        Runs the agent in the container and waits for it to finish or for the timeout.

        Args:
            container_id: Docker container id or name.
            workdir: Working directory inside the container (the repository).
            prompt_file: Path of the prompt inside the container.
            log_dir: Directory inside the container where the agent may write its logs.
            scenario: The scenario the agent is run on.
            env_file: Optional file with KEY=VALUE lines passed to ``docker exec --env-file`` (API keys).
            host_prompt_file: The prompt file as seen from the host (bind mount).
            host_log_dir: The log directory as seen from the host (bind mount).
        """
        docker_command: List[str] = ['docker', 'exec', '-w', workdir]
        if env_file:
            docker_command += ['--env-file', env_file]
        for key, value in self.environment().items():
            docker_command += ['--env', f'{key}={value}']
        docker_command += [container_id, 'bash', '-c', self.command(prompt_file, log_dir, scenario)]

        start = time.time()
        try:
            completed = subprocess.run(docker_command, capture_output=True, text=True, errors='replace',
                                       timeout=self.timeout_s)
            exit_code: Optional[int] = completed.returncode
            timed_out = False
            output = (completed.stdout or '') + (completed.stderr or '')
        except subprocess.TimeoutExpired as e:
            exit_code = None
            timed_out = True
            output = ''
            for chunk in (e.stdout, e.stderr):
                if isinstance(chunk, bytes):
                    output += chunk.decode('utf-8', errors='replace')
                elif chunk:
                    output += chunk
            subprocess.run(['docker', 'exec', container_id, 'bash', '-c', self.kill_command()],
                           capture_output=True, timeout=120)
        return AgentRun(agent=self.name, exit_code=exit_code, timed_out=timed_out,
                        duration_s=round(time.time() - start, 1), output_tail=output[-4000:])


class CodexExecAgent(CliAgent):
    """OpenAI Codex CLI in non-interactive mode (``codex exec``).

    The invocation mirrors Harbor's codex agent. A custom model provider can be
    configured for OpenAI-compatible gateways; ``wire_api='chat'`` uses the chat
    completions API, which third-party models usually implement.
    """

    name = 'codex'

    def __init__(self, model: str, base_url: Optional[str] = None, wire_api: str = 'chat',
                 provider_id: str = 'parity', provider_name: str = 'parity gateway', timeout_s: int = 1800):
        super().__init__(timeout_s=timeout_s)
        self.model = model
        self.base_url = base_url
        self.wire_api = wire_api
        self.provider_id = provider_id
        self.provider_name = provider_name

    def describe(self) -> Dict[str, object]:
        return {**super().describe(), 'model': self.model, 'base_url': self.base_url,
                'wire_api': self.wire_api if self.base_url else 'responses (built-in openai provider)',
                'codex_exec_flags': CODEX_EXEC_FLAGS}

    def config_toml(self) -> str:
        lines = [f'model = "{self.model}"']
        if self.base_url:
            lines += [
                f'model_provider = "{self.provider_id}"',
                '',
                f'[model_providers.{self.provider_id}]',
                f'name = "{self.provider_name}"',
                f'base_url = "{self.base_url}"',
                'env_key = "OPENAI_API_KEY"',
                f'wire_api = "{self.wire_api}"',
            ]
        return '\n'.join(lines) + '\n'

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        log_dir_q = shlex.quote(log_dir)
        return f'''set -o pipefail
export CODEX_HOME=/tmp/codex-home
rm -rf "$CODEX_HOME" && mkdir -p "$CODEX_HOME" {log_dir_q}
cat > "$CODEX_HOME/config.toml" <<'GGB_CODEX_CONFIG'
{self.config_toml()}GGB_CODEX_CONFIG
codex --version > {log_dir_q}/codex-version.txt 2>&1
codex exec {CODEX_EXEC_FLAGS} --model {shlex.quote(self.model)} -- "$(cat {shlex.quote(prompt_file)})" 2>&1 </dev/null | tee {log_dir_q}/codex.txt
status=${{PIPESTATUS[0]}}
if [ -d "$CODEX_HOME/sessions" ]; then rm -rf {log_dir_q}/sessions && cp -R "$CODEX_HOME/sessions" {log_dir_q}/sessions; fi
rm -rf "$CODEX_HOME"
exit "$status"
'''

    def kill_command(self) -> str:
        return 'pkill -f "codex exec" || true'


class MiniSweAgent(CliAgent):
    """mini-swe-agent (https://github.com/SWE-agent/mini-swe-agent) driving the scenario container.

    The ``mini-swe-agent`` CLI runs on the host with the same arguments Harbor's
    mini-swe-agent agent uses inside its sandbox (``--yolo``, ``-c mini``,
    ``--exit-immediately``, the litellm timeout and ``api_base``); only the
    environment differs: ``ExistingContainerEnvironment`` executes every
    command in the scenario container with ``docker exec`` instead of locally.
    The package must be importable by the interpreter running the harness.
    """

    name = 'mini-swe-agent'
    LITELLM_TIMEOUT_S = 3600  # Harbor's _DEFAULT_LITELLM_TIMEOUT_SEC

    def __init__(self, model: str, base_url: Optional[str] = None, timeout_s: int = 1800):
        super().__init__(timeout_s=timeout_s)
        self.model = model
        self.base_url = base_url

    def describe(self) -> Dict[str, object]:
        try:
            import minisweagent
            version = minisweagent.__version__
        except ImportError:
            version = None
        return {**super().describe(), 'model': self.model, 'base_url': self.base_url,
                'mini_swe_agent_version': version, 'config': 'mini', 'litellm_timeout_s': self.LITELLM_TIMEOUT_S}

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        raise NotImplementedError('mini-swe-agent runs on the host, see run()')

    def run(self, container_id: str, workdir: str, prompt_file: str, log_dir: str, scenario: dict,
            env_file: Optional[str] = None, host_prompt_file: Optional[str] = None,
            host_log_dir: Optional[str] = None) -> AgentRun:
        import os
        import signal
        import sys
        from pathlib import Path

        if not host_prompt_file or not host_log_dir:
            raise ValueError('mini-swe-agent needs the host paths of the prompt and the log directory')
        task = Path(host_prompt_file).read_text()
        trajectory = Path(host_log_dir) / 'mini-swe-agent.trajectory.json'
        command = [
            sys.executable, '-m', 'minisweagent.run.mini',
            '--yolo', f'--model={self.model}', f'--task={task}', f'--output={trajectory}',
            '--cost-limit', '0',
            '-c', 'mini',
            '-c', f'model.model_kwargs.timeout={self.LITELLM_TIMEOUT_S}',
        ]
        if self.base_url:
            command += ['-c', f'model.model_kwargs.api_base={self.base_url}']
        command += [
            '--environment-class', 'src.agent_client.agents.mswea_environment.ExistingContainerEnvironment',
            '-c', f'environment.container={container_id}',
            '-c', f'environment.cwd={workdir}',
            '--exit-immediately',
        ]
        env = {**os.environ, 'MSWEA_CONFIGURED': 'true', 'MSWEA_COST_TRACKING': 'ignore_errors'}
        if env_file:
            for line in Path(env_file).read_text().splitlines():
                if '=' in line:
                    key, value = line.split('=', 1)
                    env[key] = value
        repo_root = Path(__file__).resolve().parents[3]  # the module path above must be importable
        start = time.time()
        process = subprocess.Popen(command, cwd=repo_root, env=env, text=True, errors='replace',
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
        try:
            output, _ = process.communicate(timeout=self.timeout_s)
            exit_code: Optional[int] = process.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            exit_code = None
            timed_out = True
        (Path(host_log_dir) / 'mini-swe-agent.txt').write_text(output or '')
        return AgentRun(agent=self.name, exit_code=exit_code, timed_out=timed_out,
                        duration_s=round(time.time() - start, 1), output_tail=(output or '')[-4000:])


class SandboxMiniSweAgent(CliAgent):
    """mini-swe-agent installed in the scenario container and run there, as Harbor runs it.

    The image must hold the agent, see ``docker/parity/Dockerfile``. The command
    is the one Harbor's mini-swe-agent agent builds for an OpenAI-compatible
    endpoint, the ``X-Session-ID`` header included, so the agent process, its
    working directory and the way its commands run are the same on both sides.
    One thing differs from Harbor's command, on both sides of the parity run:
    the task is given in a config file instead of ``--task`` (see
    ``task_config_yaml``). The task is the prompt without the blank lines it
    starts with, which Harbor removes from an instruction.

    With ``capture`` no model is called. mini-swe-agent runs with its
    deterministic test model, whose first command runs the collectors of
    ``docker/parity`` and whose second one submits. The collectors therefore
    see what a command of the agent sees, and the trajectory shows the prompt
    the agent received.
    """

    name = 'mini-swe-agent'
    LITELLM_TIMEOUT_S = 3600  # Harbor's _DEFAULT_LITELLM_TIMEOUT_SEC
    COLLECTORS = ('collect_task_state.py', 'collect_environment.py')

    def __init__(self, model: str, base_url: Optional[str] = None, timeout_s: int = 1800, capture: bool = False,
                 probe_hosts: Optional[List[str]] = None):
        super().__init__(timeout_s=timeout_s)
        self.model = model
        self.base_url = base_url
        self.capture = capture
        self.probe_hosts = probe_hosts or []
        self._session_id: Optional[str] = None

    def describe(self) -> Dict[str, object]:
        return {**super().describe(), 'model': self.model, 'base_url': self.base_url,
                'execution': 'in-container', 'config': 'mini', 'litellm_timeout_s': self.LITELLM_TIMEOUT_S,
                'task_passed_as': 'run.task of a config file',
                'model_class': 'deterministic (no model call)' if self.capture else None}

    def environment(self) -> Dict[str, str]:
        return {'MSWEA_CONFIGURED': 'true', 'MSWEA_COST_TRACKING': 'ignore_errors'}

    def kill_command(self) -> str:
        return KILL_ALL_PROCESSES

    def capture_command(self, log_dir: str) -> str:
        probes = ''.join(f' --probe-host {shlex.quote(host)}' for host in self.probe_hosts)
        return (f'python3 {shlex.quote(log_dir)}/collect_task_state.py . --output {shlex.quote(log_dir)}/task-state.json'
                f' && python3 {shlex.quote(log_dir)}/collect_environment.py{probes}'
                f' --output {shlex.quote(log_dir)}/environment.json && echo captured')

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        config_flags = f'-c mini -c model.model_kwargs.timeout={self.LITELLM_TIMEOUT_S} '
        if self._session_id:
            header = f'model.model_kwargs.extra_headers.X-Session-ID={self._session_id}'
            config_flags += f'-c {shlex.quote(header)} '
        if self.base_url:
            config_flags += f"-c {shlex.quote('model.model_kwargs.api_base=' + self.base_url)} "
        config_flags += f'-c {shlex.quote(log_dir + "/task.yaml")} '
        if self.capture:
            outputs = json.dumps(deterministic_outputs([self.capture_command(log_dir)]))
            config_flags += ('-c model.model_class=deterministic -c environment.timeout=900 '
                             f'-c {shlex.quote("model.outputs=" + outputs)} ')
        trajectory = f'{log_dir}/mini-swe-agent.trajectory.json'
        # The harness starts the container with GIT_TERMINAL_PROMPT=0 for its own clone; a Harbor sandbox has no
        # such variable.
        return ('unset GIT_TERMINAL_PROMPT; '
                'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; '
                'else export PATH="$HOME/.local/bin:$PATH"; fi; '
                f'mini-swe-agent --yolo --model={shlex.quote(self.model)} '
                f'--output={shlex.quote(trajectory)} --cost-limit 0 '
                f'{config_flags}'
                f'--exit-immediately 2>&1 </dev/null | tee {shlex.quote(log_dir + "/mini-swe-agent.txt")}')

    def run(self, container_id: str, workdir: str, prompt_file: str, log_dir: str, scenario: dict,
            env_file: Optional[str] = None, host_prompt_file: Optional[str] = None,
            host_log_dir: Optional[str] = None) -> AgentRun:
        import shutil
        from pathlib import Path

        if not host_prompt_file or not host_log_dir:
            raise ValueError('mini-swe-agent needs the host paths of the prompt and the log directory')
        host_dir = Path(host_log_dir)
        task = without_leading_blank_lines(Path(host_prompt_file).read_text())
        (host_dir / 'task.yaml').write_text(task_config_yaml(task))
        helpers = ['task.yaml']
        if self.capture:
            source = Path(__file__).resolve().parents[3] / 'docker' / 'parity'
            for name in self.COLLECTORS:
                shutil.copyfile(source / name, host_dir / name)
            helpers += self.COLLECTORS
        self._session_id = f'{Path(log_dir).parent.name}-{Path(log_dir).name}__agent'
        try:
            return super().run(container_id, workdir, prompt_file, log_dir, scenario, env_file=env_file,
                               host_prompt_file=host_prompt_file, host_log_dir=host_log_dir)
        finally:
            for name in helpers:
                (host_dir / name).unlink(missing_ok=True)


class OracleAgent(CliAgent):
    """Reproduces the ground truth.

    The original harness clones the complete repository, so the ground truth
    is available inside the container (unlike in the Harbor task image, where
    it is purged). This agent validates the environment setup and the
    evaluator.

    * merge: commits the ground-truth merge result, which must solve every
      scenario.
    * interactive rebase: executes the todo list as it is, which keeps the
      original commits.
    * iterative committing: puts the original commits on the branch.

    The LLM judge can only call the original history a tie, so the last two
    are solved with ``--oracle-mode`` only.
    """

    name = 'oracle'

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        scenario_type = scenario.get('scenario_type', 'merge')
        if scenario_type == 'file_commit_chain_scenario-rebase':
            return 'git rebase --continue && git status && git log --oneline -8'
        if scenario_type == 'file_commit_chain_scenario-chunk':
            newest_commit = shlex.quote(scenario['newest_commit'])
            return (f'git merge --quiet --ff-only {newest_commit} && rm -f all_changes.patch file_changes.patch '
                    f'&& git status && git log --oneline -8')
        merge_commit = shlex.quote(scenario['merge_commit_hash'])
        return (f'git read-tree -u --reset {merge_commit} && git commit -q --no-edit '
                f'&& git status && git log --oneline -3')


class NopAgent(CliAgent):
    """Does nothing (negative control: must solve no scenario)."""

    name = 'nop'

    def command(self, prompt_file: str, log_dir: str, scenario: dict) -> str:
        return 'true'


def build_agent(name: str, model: Optional[str] = None, base_url: Optional[str] = None,
                wire_api: str = 'chat', timeout_s: int = 1800, in_container: bool = False,
                capture: bool = False, probe_hosts: Optional[List[str]] = None) -> CliAgent:
    if name == 'codex':
        if not model:
            raise ValueError('--model is required for the codex agent')
        return CodexExecAgent(model=model, base_url=base_url, wire_api=wire_api, timeout_s=timeout_s)
    if name == 'mini-swe-agent':
        if not model:
            raise ValueError('--model is required for the mini-swe-agent agent')
        if in_container:
            return SandboxMiniSweAgent(model=model, base_url=base_url, timeout_s=timeout_s, capture=capture,
                                       probe_hosts=probe_hosts)
        if capture:
            raise ValueError('--capture needs --agent-in-container')
        return MiniSweAgent(model=model, base_url=base_url, timeout_s=timeout_s)
    if name == 'oracle':
        return OracleAgent(timeout_s=timeout_s)
    if name == 'nop':
        return NopAgent(timeout_s=timeout_s)
    raise ValueError(f'Unknown agent {name!r}')
