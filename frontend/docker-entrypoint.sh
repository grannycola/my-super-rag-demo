#!/bin/sh
set -e
if [ -f /etc/letsencrypt/live/docsrag.am/fullchain.pem ]; then
  cp /etc/nginx/nginx.ssl.conf /etc/nginx/conf.d/default.conf
fi
exec /docker-entrypoint.sh nginx -g "daemon off;"
