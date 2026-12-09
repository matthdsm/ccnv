FROM ghcr.io/prefix-dev/pixi:0.86.0 AS build

WORKDIR /app
COPY pyproject.toml pixi.lock Cargo.toml Cargo.lock README.md LICENSE.md ./
COPY crates ./crates
COPY src ./src

RUN rm -f /app/src/ccnv/*.so /app/src/ccnv/*.dylib /app/src/ccnv/*.pyd \
    && pixi install --locked -e prod \
    && pixi shell-hook --as-is -e prod -s bash > /shell-hook \
    && rm -rf /app/.pixi/envs/prod/lib/rustlib \
        /app/.pixi/envs/prod/lib/librustc_driver* \
        /app/.pixi/envs/prod/lib/libLLVM* \
        /app/.pixi/envs/prod/bin/rust* \
        /app/.pixi/envs/prod/bin/cargo* \
        /app/.pixi/envs/prod/bin/maturin* \
        /app/.pixi/envs/prod/bin/*-conda-linux-gnu-* \
        /app/.pixi/envs/prod/libexec/gcc* \
    && printf '#!/bin/bash\n' > /app/entrypoint.sh \
    && cat /shell-hook >> /app/entrypoint.sh \
    && printf '\nexec "$@"\n' >> /app/entrypoint.sh \
    && chmod -R a+rX /app/.pixi/envs/prod /app/src /app/pyproject.toml /app/entrypoint.sh

FROM ubuntu:26.04 AS production

WORKDIR /app
COPY --from=build /app/.pixi/envs/prod /app/.pixi/envs/prod
COPY --from=build --chmod=0755 /app/entrypoint.sh /app/entrypoint.sh
COPY --from=build /app/src /app/src
COPY --from=build /app/pyproject.toml /app/pyproject.toml

USER ubuntu
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["ccnv"]
