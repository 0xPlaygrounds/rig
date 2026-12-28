<div style="display: flex; align-items: center; justify-content: center;">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="../../../img/rig_logo_dark.svg">
        <source media="(prefers-color-scheme: light)" srcset="../../../img/rig_logo.svg">
        <img src="../../../img/rig_logo.svg" width="200" alt="Rig logo">
    </picture>
    <span style="font-size: 48px; margin: 0 20px; font-weight: regular; font-family: Open Sans, sans-serif;"> + </span>
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://companieslogo.com/img/orig/MDB_BIG.D-96d632a9.png?t=1720244492">
        <source media="(prefers-color-scheme: light)" srcset="https://cdn.iconscout.com/icon/free/png-256/free-mongodb-logo-icon-download-in-svg-png-gif-file-formats--wordmark-programming-langugae-freebies-pack-logos-icons-1175140.png?f=webp&w=256">
        <img src="https://cdn.iconscout.com/icon/free/png-256/free-mongodb-logo-icon-download-in-svg-png-gif-file-formats--wordmark-programming-langugae-freebies-pack-logos-icons-1175140.png?f=webp&w=256" width="200" alt="MongoDB logo">
    </picture>
</div>

<br><br>

# Rig MongoDB integration

`rig_vector_stores::mongodb` implements a Rig vector store based on MongoDB.

`MongoDbVectorIndex::new` appends `rig-vector-stores` and its version to the client's
handshake metadata, so MongoDB servers can attribute the traffic. Connections
the client opened before that call keep their old metadata.

## Usage

```sh
cargo add rig-vector-stores --features mongodb
cargo add rig-core
```

See [the MongoDB example](../examples/vector_search_mongodb.rs).
