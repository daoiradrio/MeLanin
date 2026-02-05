#!/bin/bash

pip install --user pandas
pip install --user ase
pip install --user lightning

pip uninstall torch
pip install --user torch==2.5.1
pip install --user torch-scatter -f https://pytorch-geometric.com/whl/torch-2.5.1+cpu.html
pip install --user torch-cluster -f https://pytorch-geometric.com/whl/torch-2.5.1+cpu.html
pip install --user torch-sparse -f https://pytorch-geometric.com/whl/torch-2.5.1+cpu.html
pip install --user torch-geometric
