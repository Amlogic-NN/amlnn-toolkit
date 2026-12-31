#!/bin/bash
for req in $(cat requirements_aarch64.txt); do pip install $req; done
