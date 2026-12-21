# Rig Timotheia integration

Tools for [Timotheia](https://timotheia.com) settlement, so a Rig agent can
inspect how an escrowed deal would be structured before anyone signs or funds
anything. Every tool here is read-only or a dry run: no private key, no
transaction, no funds move.

## Installation

```bash
cargo add rig-timotheia
```

Or through the facade: `rig = { version = "*", features = ["timotheia"] }`,
then `rig::timotheia::...`.

## Tools

- `ListBlocks` (`timotheia_list_blocks`): the settlement blocks Timotheia
  offers, with the chains each one runs on.
- `DryRunTemplate` (`timotheia_dry_run_template`): validates a template
  request with `dryRun: true` and returns the steps and fee it would take,
  or the exact fields still missing.
- `GetAgreement` (`timotheia_get_agreement`): the public status of one
  agreement by id and chain.

## Usage

```rust
use rig_timotheia::{DryRunTemplate, GetAgreement, ListBlocks, TimotheiaClient};

let client = TimotheiaClient::new();
let tools = (
    ListBlocks::new(client.clone()),
    DryRunTemplate::new(client.clone()),
    GetAgreement::new(client),
);
```

Register the tools with your agent the same way as any other Rig tool. The
base URL defaults to `https://api.timotheia.com` and can be pointed at
another deployment with `TimotheiaClient::with_base_url`.
