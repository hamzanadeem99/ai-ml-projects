#!/bin/sh
# Build or refresh the search index before serving. Incremental: unchanged chunks are not re-embedded,
# so restarting the container after editing documents is all it takes to publish them.
set -eu
if [ "${RAG_AUTO_INGEST:-true}" = "true" ]; then
  echo "entrypoint: updating the index from ${DOCS_DIR:-data/docs}"
  rag ingest
fi
exec "$@"
