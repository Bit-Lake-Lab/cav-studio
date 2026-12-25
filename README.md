# CavStudio

Train models on one PC, a home lab or a company's machines, and watch them
train.

- **CavStudio** — the desktop app (Compose Multiplatform): instances,
  datasets and their variants, architectures as blocks, runs with live
  metrics per instance, a playground for the trained model.
- **cav-studio-control** — the control plane the app starts (or a shared
  one): enrollment codes, scheduler, elastic DiLoCo rounds, store.
- **cav-studio-agent** — one per machine or container: joins with a code,
  measures itself and trains its share of each round.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/API.md](docs/API.md).

## Layout

```text
rust/      Cargo workspace: cav-studio-proto, -engine, -control, -agent
app/       Gradle project of the desktop app
docker/    agent image and a two-agent compose file
scripts/   end-to-end checks
docs/      architecture and API contract
```

## Status

Private. Not to be published: see the IP note in the company reports.

## Licence

CavStudio is free software under the Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
