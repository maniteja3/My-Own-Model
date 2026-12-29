"""Backward-compatible command name for the inference text generator."""

from inference.text_generation import main


if __name__ == "__main__":
    raise SystemExit(main())
