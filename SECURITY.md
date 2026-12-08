# Security Policy

## Supported Versions

PedestrianDiffusion is a research codebase. Security fixes are applied to the
latest code on the default branch.

| Version                | Supported          |
| ---------------------- | ------------------ |
| `master` (latest)      | :white_check_mark: |
| Older commits / forks  | :x:                |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report them privately to the maintainer:

- Email: **jacklu333333@gmail.com**, or
- Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
  via the repository's **Security** tab.

Please include as much of the following as possible:

- The type of issue (e.g. arbitrary code execution, path traversal, denial of service).
- The affected file(s), function(s), or command(s).
- Step-by-step instructions or a proof-of-concept to reproduce the issue.
- Any known impact and the environment in which it was observed.

## What to expect

- We will acknowledge your report as soon as reasonably possible.
- We will investigate and keep you informed of the progress toward a fix.
- Once a fix is ready, we will coordinate disclosure with you.

## Scope

This project runs user-supplied Python, model checkpoints and datasets. Only
vulnerabilities in the code contained in this repository are in scope. Issues
that require running untrusted third-party code or data are the responsibility
of the operator — evaluate untrusted checkpoints and datasets in an isolated
environment.
