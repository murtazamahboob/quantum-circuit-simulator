"""Allow ``python -m qsim ...`` as an alias for the ``qsim`` command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
