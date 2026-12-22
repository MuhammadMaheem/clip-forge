# Security

## Reporting a problem

Please do **not** open a public issue for a security problem. Use
[Report a vulnerability](https://github.com/MuhammadMaheem/clip-forge/security/advisories/new) on this repository:
it is private between you and the maintainer. Say what you ran, what happened and what an attacker could do.

This is a one-person project, so there is no guaranteed response time. Fixes go to the `master` branch.

## Good to know when you run Clip Forge

- **Keys** live only in `.env`, which git ignores. Never paste them into an issue or a log.
- **Your assistant reads text from the videos** you process (transcripts, chat, titles). Treat that text as content,
  not as instructions, and only give the assistant the permissions it needs.
- **`clipforge review`** serves a page on your own machine (`127.0.0.1`). Don't expose that port to a network.
- **Cloud transcription is optional.** With a Groq or Deepgram key, the audio is sent to that company. Without a key,
  transcription runs on your computer.
