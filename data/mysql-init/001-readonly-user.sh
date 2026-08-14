#!/usr/bin/env bash
set -euo pipefail

readonly_user="${MYSQL_READONLY_USER:-techhub_readonly}"
readonly_password="${MYSQL_READONLY_PASSWORD:?MYSQL_READONLY_PASSWORD is required}"

if [[ ! "$readonly_user" =~ ^[A-Za-z0-9_]+$ ]]; then
  echo "MYSQL_READONLY_USER contains unsupported characters" >&2
  exit 1
fi
if [[ "$readonly_password" == *"'"* || "$readonly_password" == *$'\n'* ]]; then
  echo "MYSQL_READONLY_PASSWORD contains unsupported characters" >&2
  exit 1
fi

mysql --protocol=socket -uroot -p"${MYSQL_ROOT_PASSWORD}" <<SQL
CREATE USER IF NOT EXISTS '${readonly_user}'@'%' IDENTIFIED BY '${readonly_password}';
GRANT SELECT ON \`${MYSQL_DATABASE}\`.* TO '${readonly_user}'@'%';
FLUSH PRIVILEGES;
SQL
