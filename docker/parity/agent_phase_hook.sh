#!/bin/sh
# Usage: agent_phase_hook.sh restrict|open <container name>
#
# restrict: the container can only open TCP 443 to the addresses of the hosts
#           in $GGB_ALLOWED_HOSTS (space separated, the model endpoint first),
#           as the Harbor task sandboxes can during the agent phase. The names
#           are pinned in the container's /etc/hosts because DNS is not
#           reachable any more, and the result is checked from inside the
#           container.
# open:     lifts the limit again.
#
# Runs as root on the Docker host; uses the DOCKER-USER chain of iptables.
set -eu
mode=$1
name=$2
hosts=${GGB_ALLOWED_HOSTS:?set GGB_ALLOWED_HOSTS to the allowed host names, the model endpoint first}
model_host=${hosts%% *}
chain="GGB-$(printf '%s' "$name" | cksum | cut -d' ' -f1)"
ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$name")
[ -n "$ip" ] || { echo "no address for container $name" >&2; exit 1; }

lift() {
    while iptables -D DOCKER-USER -s "$ip" -j "$chain" 2>/dev/null; do :; done
    while iptables -D INPUT -s "$ip" -j REJECT 2>/dev/null; do :; done
    iptables -F "$chain" 2>/dev/null || true
    iptables -X "$chain" 2>/dev/null || true
    docker exec "$name" sh -c "grep -v ' # agent phase\$' /etc/hosts > /tmp/.hosts; cat /tmp/.hosts > /etc/hosts; rm -f /tmp/.hosts"
}

case "$mode" in
restrict)
    lift
    iptables -N "$chain"
    pinned=''
    for host in $hosts; do
        addresses=$(python3 -c "import socket,sys; print(' '.join(sorted({a[4][0] for a in socket.getaddrinfo(sys.argv[1], 443, socket.AF_INET)})))" "$host")
        [ -n "$addresses" ] || { echo "cannot resolve $host" >&2; exit 1; }
        for address in $addresses; do
            iptables -A "$chain" -d "$address" -p tcp --dport 443 -j RETURN
        done
        pinned="$pinned${addresses%% *} $host # agent phase
"
    done
    iptables -A "$chain" -j REJECT
    iptables -I DOCKER-USER 1 -s "$ip" -j "$chain"
    # The Docker host itself is not behind DOCKER-USER.
    iptables -I INPUT 1 -s "$ip" -j REJECT
    printf '%s' "$pinned" | docker exec -i "$name" sh -c 'cat >> /etc/hosts'
    docker exec "$name" python3 -c "
import socket, sys
def reachable(target, port=443):
    try:
        socket.create_connection((target, port), timeout=8).close()
        return True
    except OSError:
        return False
problems = []
if not reachable('$model_host'):
    problems.append('the model endpoint is not reachable')
for target in ('github.com', '140.82.112.3', '1.1.1.1'):
    if reachable(target):
        problems.append(target + ' is reachable')
if problems:
    sys.exit('agent phase network check failed: ' + '; '.join(problems))
"
    echo "restricted $name ($ip) to: $hosts"
    ;;
open)
    lift
    echo "opened $name ($ip)"
    ;;
*)
    echo "usage: $0 restrict|open <container name>" >&2
    exit 2
    ;;
esac
