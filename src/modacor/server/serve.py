# SPDX-License-Identifier: BSD-3-Clause
# /usr/bin/env python3
# -*- coding: utf-8 -*-

"""Application factory of the runtime API service, for ASGI servers: ``uvicorn modacor.server.serve:main --factory``.

Run as a script, it starts the service through ``modacor serve`` and takes the same options (see ``--help``).
"""

import sys

from modacor.server.api import create_app
from modacor.server.session_manager import SessionManager


def main():
    return create_app(SessionManager())


if __name__ == "__main__":
    from modacor.cli import main as cli_main

    raise SystemExit(cli_main(["serve", *sys.argv[1:]]))
