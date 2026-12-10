# Security

## Reporting a problem

Please report security problems privately through GitHub: the repository's Security tab, "Report a vulnerability".
Do not open a public issue for them.

## What tollfree is meant to guarantee

A report is most useful when it breaks one of these:

- It listens on a loopback address only, and refuses to start on any other.
- Every endpoint, `/health` included, needs the one API key.
- It never reads, logs or forwards the CLIs' login tokens.
- The CLIs get an allowlisted environment, so no API key or cloud credential reaches them.
- Logs never hold prompts, images, replies or keys.
- Under the systemd units, the service sees an empty home folder except for the repo, its config, its login folders and the CLIs' install folders.

## Out of scope

tollfree is for one person on their own machine.
Exposing it on a network, sharing its key, or putting it in front of other people's requests is unsupported, and against the vendors' terms (see [Terms](README.md#terms)).
