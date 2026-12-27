#!/usr/bin/env bash
# Install the tools this flow needs, from conda packages only
# (conda.anaconda.org): no Docker, Nix or system packages. Linux x86-64.
#
#   bash asic/sky130/setup.sh                    # into asic/sky130/tools (gitignored)
#   SKY130_TOOLS=/some/dir bash asic/sky130/setup.sh
#
# What it puts there (about 2 GB):
#   mm/   micromamba, from its conda-forge package (micro.mamba.pm, the usual
#         installer, is not reachable from every network)
#   ys/   yosys 0.71 (conda-forge). 0.72 crashes on this design in fsm_extract.
#   or/   OpenROAD 2.0-12381 (litex-hub, March 2024). That package was built
#         against Anaconda's 'defaults' channel; its libraries come from
#         conda-forge instead, where boost 1.73 is called boost-cpp, and it
#         also needs fmt 8.
#   pdk/  the sky130A PDK (litex-hub open_pdks 1.0.471, a 1.3 GB download), of
#         which only the high-density cells and their OpenLane settings are
#         unpacked
# Each step is skipped if its result is already there.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=${SKY130_TOOLS:-$here/tools}
CH=https://conda.anaconda.org
if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo "setup.sh: the OpenROAD package is linux-64 only" >&2
    exit 1
fi
mkdir -p "$T"
cd "$T"
export MAMBA_ROOT_PREFIX="$T/mamba"
MM="$T/mm/bin/micromamba"

if [ ! -x "$MM" ]; then
    echo "=== micromamba"
    curl -fsSL -o micromamba.tar.bz2 "$CH/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2"
    mkdir -p mm
    tar -xjf micromamba.tar.bz2 -C mm bin/micromamba
    rm micromamba.tar.bz2
fi

if [ ! -x ys/bin/yosys ]; then
    echo "=== yosys"
    "$MM" create -y -q -p "$T/ys" -c conda-forge --override-channels yosys=0.71
fi

if [ ! -x or/bin/openroad ]; then
    echo "=== OpenROAD"
    "$MM" create -y -q -p "$T/or" -c conda-forge --override-channels \
        python=3.7 qt=5.9.7 spdlog=1.9.2 fmt=8.1 tk=8.6 zlib=1.2.13 boost-cpp=1.73 _openmp_mutex
    curl -fsSL -o openroad.tar.bz2 \
        "$CH/litex-hub/linux-64/openroad-2.0_12381_g01bba3695-20240223_100318_py37.tar.bz2"
    tar -xjf openroad.tar.bz2 -C "$T/or"
    rm openroad.tar.bz2
fi

LIB=pdk/share/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
if [ ! -f "$LIB" ]; then
    echo "=== sky130A PDK (1.3 GB download, a few minutes to unpack)"
    curl -fsSL -o pdk.tar.bz2 \
        "$CH/litex-hub/noarch/open_pdks.sky130a-1.0.471_0_g97d0844-20240223_100318.tar.bz2"
    mkdir -p pdk
    tar -xjf pdk.tar.bz2 -C pdk --wildcards \
        'share/pdk/sky130A/libs.ref/sky130_fd_sc_hd/*' \
        'share/pdk/sky130A/libs.tech/openlane/sky130_fd_sc_hd/*'
    rm pdk.tar.bz2
fi

# the synthesis library: the typical corner without the cells OpenLane keeps
# out of synthesis
if [ ! -f hd_tt_synth.lib ]; then
    python3 "$here/prep_lib.py" "$LIB" pdk/share/pdk/sky130A/libs.tech/openlane/sky130_fd_sc_hd hd_tt_synth.lib
fi

"$MM" clean -a -y -q > /dev/null 2>&1 || true      # the package cache, ~0.5 GB
echo "yosys     $("$T/ys/bin/yosys" -V | cut -d' ' -f1-2)"
echo "openroad  $(LD_LIBRARY_PATH="$T/or/lib" QT_QPA_PLATFORM=offscreen "$T/or/bin/openroad" -version 2>&1 | head -1)"
echo "pdk       $T/pdk/share/pdk/sky130A"
