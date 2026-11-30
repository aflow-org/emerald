# Copyright (C) 2026 AFLOW-EMERALD group
# This file is distributed under the terms of the
# GNU General Public License v3.0 or later. See the file `LICENSE`
# in the root directory of this repository or,
# http://github.com/aflow-org/emerald/LICENCE.
#
# Written by Stefano Campanaro <stefano@campanaro.net>, 2026
# config.py -- package configuration (config.yml, or config.default.yml) and the optional
# PostgreSQL connection of the band-job log (opened only if use_database: true).
from pathlib import Path

import yaml

base_dir = Path(__file__).parent
config_file = base_dir / "config.yml"
config_file = config_file if config_file.exists() else base_dir / "config.default.yml"
with open(config_file) as f:
    config = yaml.safe_load(f)

USE_DATABASE = config['use_database']
conn = None
if USE_DATABASE:
    import psycopg2
    conn = psycopg2.connect(
        host=config['database']['host'],
        dbname=config['database']['name'],
        user=config['database']['user'],
        password=config['database']['password']
    )
