# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# remote.py -- helpers of the remote band-job workflow (Multilayer.bands2D_remote): job-id counter on
# the HPC host over ssh and the optional PostgreSQL job log (config.py).
import subprocess

from . import config


def sql_repr(value):
    """Literal used in the logged query text (debug only)."""
    return repr(value)


def debug_query(query, params):
    """Return the query text with %s placeholders substituted in, for logging/debugging only."""
    for p in params:
        query = query.replace("%s", sql_repr(p), 1)
    return query


def insert_row(data):
    """Insert a row into the 'jobs' table and return the new row's id."""
    columns = ", ".join(data.keys())
    values = [str(val) for val in data.values()]
    placeholders = ", ".join(["%s"] * len(values))
    query = f" INSERT INTO jobs ({columns}) VALUES ({placeholders}) RETURNING id "
    conn = config.conn
    if conn is None:
        raise RuntimeError("insert_row: no database connection (use_database: false in config.yml)")
    with conn.cursor() as cur:
        cur.execute(query, tuple(data.values()))
        row_id = cur.fetchone()[0]

    conn.commit()
    return row_id


def remote_job_id(host):
    """Read/increment a remote counter file (id.txt) over SSH and return the next job id."""
    result = subprocess.run(
        ["ssh", host, "cat id.txt"],
        capture_output=True, timeout=9,
        text=True
    )

    content = result.stdout.strip()
    if content == "":
        content = 0

    new_id = int(content) + 1
    subprocess.run(
        ["ssh", host, f"echo {new_id} > id.txt"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return new_id
