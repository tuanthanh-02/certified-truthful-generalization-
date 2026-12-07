#!/usr/bin/env bash
# Kept for habit: the checks now live in the Makefile, so there is one list to keep honest.
cd "$(dirname "$0")" && exec make check
