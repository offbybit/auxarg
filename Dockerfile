FROM rust:1.86-slim AS builder

WORKDIR /opt/auxarg
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY scripts ./scripts
COPY source_data ./source_data

RUN cargo test --release && cargo build --release

FROM debian:bookworm-slim
COPY --from=builder /opt/auxarg/target/release/auxarg /usr/local/bin/auxarg
ENTRYPOINT ["/usr/local/bin/auxarg"]
