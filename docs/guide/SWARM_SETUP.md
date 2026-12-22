# Pair a text worker

**Operator preview for trusted machines.** Start with one Pandora Station coordinator on Windows or macOS and one Linux text worker. The worker can run in a separate VM. It needs Python 3.11+, OpenSSH, systemd and a local text model. No public port or cloud model is required.

## For your setup assistant

> Read this guide and check both machines before changing anything. Verify the SSH host key with me through a trusted channel. Use a dedicated restricted account and a synthetic test brief. Keep credentials outside prompts, code, exports and the shared folder. Report what you verified, including version, capabilities and any missing prerequisites.

## Worker

1. Run a compatible local model service on loopback at `127.0.0.1:18137`. Use the model alias `text-9b` or set `PANDORA_TEAM_MODEL_ALIAS` in the worker service. The service must implement authenticated `/health` and `/v1/chat/completions` with JSON schema output. The pilot used llama.cpp and Qwen3.5 9B, a 4,096-token context, two CPU threads and no vision. Other combinations need testing.
2. Copy [team_worker.py](../../pandora/team_worker.py) to `/opt/pandora-text/peer.py` as a root-owned file. Create a dedicated unprivileged `textpeer` account with no admin rights. Give it a private writable `/var/lib/pandora-text/inbox` and parent directory. Allow it to read the model service's private token at `/opt/pandora-text/reviewer.key`. Keep the file owner-controlled with no access by other accounts.
3. Restrict this account to a dedicated SSH key. In its root-controlled authorized keys file, prefix the **public** key with the following options. Disable other login methods for this account. Keep the key and SSH configuration outside all agent workspaces.

```text
restrict,command="/usr/bin/python3 -I -B /opt/pandora-text/peer.py rpc" ssh-ed25519 REPLACE_WITH_PUBLIC_KEY
```

4. Use a systemd path unit with `PathExists=/var/lib/pandora-text/inbox/wake` to activate a matching one-shot service. Run it as `textpeer` with `ExecStart=/usr/bin/python3 -I -B /opt/pandora-text/peer.py work`. Set `TimeoutStartSec=3600`, restrict network access to loopback, and allow writes only under `/var/lib/pandora-text`. Enable the path unit. Schedule the same service command with `recover` instead of `work` on boot and every five minutes.
5. Check the advertised model, CPU slots and context. Override `PANDORA_TEAM_MODEL_LABEL`, `PANDORA_TEAM_CPU_SLOTS`, `PANDORA_TEAM_CONTEXT` and `PANDORA_TEAM_WORKER_ID` in the owner-controlled RPC environment if needed. Do not allow clients to set those fields. Keep the two clocks within a minute of each other.

## Coordinator

Use an owner-controlled SSH config outside Pandora Station. Replace each example value. Verify the host key independently before saving it. Use the system OpenSSH client. The coordinator enforces batch mode, pinned host keys and a fixed alias.

```text
Host pandora-text-peer
    HostName your-private-worker
    User textpeer
    IdentityFile ~/.ssh/team_worker
    UserKnownHostsFile ~/.ssh/team_hosts
```

Test the restricted endpoint from the coordinator first. This command requests capabilities only.

```sh
echo '{"op":"card"}' | ssh -F /absolute/path/team.conf -o BatchMode=yes -o StrictHostKeyChecking=yes -T pandora-text-peer
```

Expect version 1, text only, model ready, one available slot and no tools, web or memory sharing. A shell prompt means the pairing is unsafe. Stop and correct the restricted login.

Set `PANDORA_TEAM_SSH_CONFIG` to the **absolute path** of the trusted config in the same terminal that launches Pandora. It is a local operator setting. Never point it at an imported project.

| Terminal | Before launching from that terminal |
| --- | --- |
| PowerShell | `$env:PANDORA_TEAM_SSH_CONFIG = "$HOME\.ssh\team.conf"` |
| macOS | `export PANDORA_TEAM_SSH_CONFIG="$HOME/.ssh/team.conf"` |

Start with [the example](Swarm.md) in **Peer only**. Then select a cached local model in Pandora and repeat in **Both agents**. Keep agent web access off. To disconnect, close Pandora, unset the variable and remove the worker's authorized key. Disable the worker path and timer if retiring it.

## Operating limits

The text is sent for eligibility checking and submission. The worker queues one request at a time. A running job drops its input from the queue. Results expire after 20 minutes and are cleared on the next cleanup or request. Short job metadata can remain for an additional day. Cancellation suppresses the answer, even when inference has already started. The model server can have its own logs and cache. Use non-sensitive material.

This pairing uses a Pandora-specific JSON protocol. Pair only endpoints you control. Do not install an arbitrary third-party SSH configuration or expose the model server to the network.
